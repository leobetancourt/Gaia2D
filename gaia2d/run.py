"""Download, reconstruct and save one Gaia DR4 source or a joint field."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_NU_EFF = 1.5    # [1/um], for sources without a Gaia colour


def _settings(source_id, radius, method, psf, fov, pixel_size, iterations, smooth_sigma, tv_weight,
              stack, min_ccds, nu_eff, motion, normalize, subsets=10):
    """Fill in defaults that depend on other settings, and reject inconsistent ones."""
    from .recon.main import METHODS, PSFS

    method = method.lower()
    if method not in METHODS:
        raise ValueError(f'method must be one of {", ".join(METHODS)}.')
    uses_psf = method in ('rl', 'os_em', 'admm_tv')
    iterations = (20 if method == 'os_em' else 200) if iterations is None else iterations
    psf = psf.lower()
    if psf not in PSFS:
        raise ValueError(f'psf must be one of {", ".join(PSFS)}.')
    if psf != 'none' and not uses_psf:
        raise ValueError(f'{method} has no forward model, so it cannot use a PSF; use psf="none".')
    if psf == 'mean2d' and method != 'rl':
        raise ValueError('psf="mean2d" works only with method="rl".')
    if method == 'fbp' and radius is not None:
        raise ValueError('fbp cannot combine several sources; use rl, os_em, admm_tv or faststack.')
    if motion not in ('fit', 'gaia', 'none'):
        raise ValueError('motion must be fit, gaia or none.')
    if isinstance(source_id, bool) or not 0 < int(source_id) < 2**63:
        raise ValueError('source_id must be a positive DR4 int64 identifier.')
    if radius is not None and not 0 < radius <= 60:
        raise ValueError('radius must be between 0 and 60 arcsec.')
    if iterations < 1 or min_ccds < 1 or subsets < 1:
        raise ValueError('iterations, min_ccds and subsets must be at least 1.')
    smooth_sigma = (.75 if psf == 'none' else 0.) if smooth_sigma is None else smooth_sigma
    if not all(math.isfinite(x) and x >= 0 for x in (smooth_sigma, tv_weight)):
        raise ValueError('smooth_sigma and tv_weight must be finite and nonnegative.')
    if not math.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError('pixel_size must be finite and positive.')
    if nu_eff is not None and not 1. < nu_eff < 2.2:
        raise ValueError('nu_eff must be in 1/um, between 1 and 2.2.')
    if fov is None:
        width = max(6., 2*(radius or 0.)+4.) if psf == 'mean2d' else max(3., 2*(radius or 0.)+2.)
        fov = math.ceil(round(width/pixel_size, 6))*pixel_size
    n = fov/pixel_size
    if not math.isfinite(n) or n < 1.5 or not math.isclose(n, round(n), rel_tol=1e-9):
        raise ValueError('fov/pixel_size must be an integer >= 2.')
    if radius and fov < 2*radius:
        raise ValueError('fov must be at least twice radius.')
    return dict(source_id=int(source_id), method=method, psf=psf, radius_arcsec=radius, fov_arcsec=fov,
                pixel_size_arcsec=pixel_size, iterations=iterations, smooth_sigma_pix=smooth_sigma,
                tv_weight=tv_weight, stack=stack, min_ccds=min_ccds, nu_eff=nu_eff, motion=motion,
                normalize=normalize, **(dict(subsets=subsets) if method == 'os_em' else {}))


def _colour(row, override):
    if override is not None:
        return override
    for name in ('nu_eff_used_in_astrometry', 'pseudocolour'):
        value = np.ma.filled(np.ma.asarray(row[name], float), np.nan)
        if np.isfinite(value):
            return float(value)
    return DEFAULT_NU_EFF


def _astrometry(row):
    """Catalogue proper motion and parallax; 0 where Gaia has none (2-parameter solutions)."""
    return {name: float(np.nan_to_num(np.ma.filled(np.ma.asarray(row[name], float), np.nan)))
            for name in ('pmra', 'pmdec', 'parallax')}


def _code_hash():
    """One hash over the package's own code, so results from different versions are kept apart."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ('common/helpers.py', 'instrument/epoch_images.py', 'instrument/psf.py',
                 'instrument/empirical_lsf.py', 'recon/rl.py', 'recon/osem.py', 'recon/fbp.py', 'recon/faststack.py',
                 'recon/main.py', 'run.py'):
        digest.update((root/name).read_bytes())
    return digest.hexdigest()


def reconstruct(source_id, *, method='rl', psf='none', fov=None, pixel_size=.02, iterations=None,
                smooth_sigma=None, subsets=10, tv_weight=.01, stack=True, min_ccds=5, nu_eff=None, motion='fit',
                normalize=True, output_dir=None, cache_dir=None, refresh=False, login=False,
                credentials_file=None):
    """Reconstruct one Gaia DR4 source from its own epoch images. Returns a Reconstruction.

    The Reconstruction holds the image (``rec.image``), its settings and the output folder;
    ``rec.plot()`` or ``gaia2d.plot(rec)`` draws it. ``result, output_dir = reconstruct(...)``
    still works.

    See joint_reconstruct to combine the windows of every source in a field.

    method        'rl', 'os_em' (ordered subsets: faster than RL, slightly noisier), 'admm_tv',
                  'fbp' or 'faststack'
    psf           'none' (top-hat response: each sample is a box on the sky, no deconvolution),
                  'empirical' (per-window DR4 LSF; rl, os_em, admm_tv) or 'mean2d'
                  (Rowell et al. 2021 mean 2D PSF; rl only)
    fov           field width [arcsec]; default 3, or 6 for psf='mean2d'
    iterations    default 200; for os_em, passes through all subsets, default 20
    smooth_sigma  Gaussian smoothing per RL or os_em update [pixels]; default 0.75 with the
                  top-hat response, 0 with a PSF
    subsets       os_em only: number of groups the transits are split into. n passes with k
                  subsets make as many updates as n*k RL iterations
    tv_weight     total-variation strength, admm_tv only
    stack         sum the CCDs of each transit; about 8x fewer rows, slightly less information
    min_ccds      with the empirical LSF, only solve for pixels covered by this many CCDs
    nu_eff        effective wavenumber [1/um] for the LSF; default from Gaia
    motion        proper motion and parallax to remove: 'fit' to the windows, 'gaia' catalogue
                  values, or 'none' (galaxies and quasars)
    normalize     divide the image by the primary's peak: the brightest pixel within 0.2 arcsec
                  of the target. result['primary_peak'] is the divisor.
    """
    return _run(radius=None, **locals())


def joint_reconstruct(source_id, radius, *, method='rl', psf='none', fov=None, pixel_size=.02,
                      iterations=None, smooth_sigma=None, subsets=10, tv_weight=.01, stack=True,
                      min_ccds=5, nu_eff=None, motion='gaia', normalize=True, output_dir=None, cache_dir=None,
                      refresh=False, login=False, credentials_file=None):
    """Reconstruct a field from the epoch images of every DR4 source in a cone.

    Finds all DR4 sources within ``radius`` arcsec of ``source_id``, downloads their epoch
    images, and fits all their windows with one image centred on ``source_id``.
    Returns a Reconstruction, as reconstruct does.

    The other arguments are those of reconstruct, except:

    method        'rl', 'os_em', 'admm_tv' or 'faststack'; fbp cannot combine sources
    fov           default 2*radius+2 arcsec, and at least 3 (2*radius+4 and 6 for psf='mean2d')
    motion        default 'gaia': fits are unreliable for neighbours in crowded fields
    nu_eff        applied to every source; by default each uses its own Gaia colour
    normalize     the primary is ``source_id``, so a brighter neighbour peaks above 1
    """
    return _run(**locals())


def _run(source_id, radius, method, psf, fov, pixel_size, iterations, smooth_sigma, subsets, tv_weight, stack,
         min_ccds, nu_eff, motion, normalize, output_dir, cache_dir, refresh, login, credentials_file):
    settings = _settings(source_id, radius, method, psf, fov, pixel_size, iterations, smooth_sigma,
                         tv_weight, stack, min_ccds, nu_eff, motion, normalize, subsets)

    from .instrument import epoch_images
    from .recon import main, rl
    from .tools import output as saving
    from .tools.archive import Archive, write_table

    source_id, method, psf, fov = (settings[k] for k in ('source_id', 'method', 'psf', 'fov_arcsec'))
    smooth_sigma, iterations = settings['smooth_sigma_pix'], settings['iterations']
    archive = Archive(cache_dir, refresh=refresh, login=login, credentials_file=credentials_file)
    sources, target = archive.select_sources(source_id, radius)
    tables, hashes, colours = {}, {}, {}
    for row in sources:
        sid = int(row['source_id'])
        tables[sid], hashes[str(sid)] = archive.epoch_table(sid, float(row['ra']), float(row['dec']))
        if psf == 'empirical':
            colours[sid] = _colour(row, nu_eff)

    settings.update(version=_code_hash(), epoch_sha256=hashes,
                    nu_eff_used={str(k): v for k, v in colours.items()})
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    output = Path(output_dir) if output_dir else archive.cache_dir/'reconstructions'/str(source_id)/key
    path = output/'settings.json'
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError('Output settings changed; choose a new output directory.')
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2)+'\n')
    write_table(sources, output/'sources.ecsv')

    if psf == 'mean2d':
        records, audit, duplicates = epoch_images.prepare_native_windows(tables, include_2d=True)
        used = {p['source_id'] for p in records} | set(duplicates['source_id'])
    else:
        profiles, audit, summary = main.prepare_profiles(
            tables, source_id, motion=None if settings['motion'] == 'none' else settings['motion'],
            astrometry={int(row['source_id']): _astrometry(row) for row in sources})
        used = {p['source_id'] for p in profiles}
        write_table(summary, output/'registration.ecsv')
    write_table(audit, output/'selection.ecsv')
    for sid in tables:
        if sid not in used:
            message = f'No usable windows for {sid} ({main.rejection_summary(audit, sid)}).'
            if sid == source_id:
                raise ValueError(f'{message} See {output/"selection.ecsv"}.')
            print(f'{message} Continuing without this neighbour.', flush=True)

    print(f'Reconstructing {len(used)} source(s): method {method}, PSF {psf} …', flush=True)
    if psf == 'mean2d':
        result = rl.reconstruct_native_psf2d(records, float(target['ra']), float(target['dec']), fov=fov,
            pixel_size=pixel_size, n_iter=iterations, smooth_sigma_pix=smooth_sigma, cache_dir=output/'operator')
    else:
        response_fn = None
        if psf == 'empirical':
            magnitudes = {int(r['source_id']): float(np.ma.filled(np.ma.asarray(r['phot_g_mean_mag'], float), np.nan))
                          for r in sources}
            response_fn = main.empirical_response(profiles, tables, colours, magnitudes)
        result = main.solve(profiles, method=method, response_fn=response_fn, fov=fov, pixel_size=pixel_size,
            iterations=iterations, smooth_sigma=smooth_sigma, tv_weight=tv_weight, stack=stack, min_ccds=min_ccds,
            subsets=subsets)
    if not result.get('converged', result.get('solver_converged', True)):
        print(f'ADMM-TV did not converge in {iterations} iterations; raise --iterations.', flush=True)
    if not np.isfinite(result['image']).all() or result['image'].max() <= 0:
        raise ValueError('Reconstruction produced invalid or empty image values.')
    result['primary_peak'] = saving.primary_peak(result['image'], fov) if normalize else 1.
    result['image'] = result['image']/result['primary_peak']
    header = dict(PRIMPEAK=(result['primary_peak'], 'image was divided by this'), SRCID=str(source_id),
                  PSF=psf, NSOURCES=len(used), BUNIT='relative', RA_REF=float(target['ra']), DEC_REF=float(target['dec']))
    if 'iterations' in result:
        header['NITER'] = int(result['iterations'])
    if 'subsets' in result:
        header['NSUBSETS'] = int(result['subsets'])
    saving.save(result, output, title=str(source_id), fov=fov, pixel_size=pixel_size, method=method, header=header,
                extent=(radius or 0.)+saving.PLOT_EXTENT)
    print(f'Saved reconstruction: {output.resolve()}', flush=True)
    from .reconstruction import Reconstruction
    g_mag = float(np.ma.filled(np.ma.asarray(target['phot_g_mean_mag'], float), np.nan))
    return Reconstruction(result, settings, output, title=str(source_id), plot_extent=(radius or 0.)+saving.PLOT_EXTENT,
                          g_mag=g_mag)
