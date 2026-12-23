"""Run a config: gather or simulate the data, solve, and save the result."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from gaia2d.common import helpers
from gaia2d.instrument import epoch_images, noise, psf, simulation
from gaia2d.recon import faststack, fbp, rl
from gaia2d.tools import output as saving
from gaia2d.tools.archive import write_table


def _code_hashes(*modules):
    return {m.__name__: helpers.file_hash(m.__file__) for m in modules}


def _output_directory(settings, output_dir, default_parent):
    """Settings-specific directory, or ``output_dir`` if it holds no other run."""
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    output = Path(output_dir) if output_dir else Path(default_parent)/key
    path = output/'settings.json'
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError('Output settings changed; choose a new --output-dir.')
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2)+'\n')
    return output


def _check_image(image):
    if not np.isfinite(image).all() or image.max() <= 0:
        raise ValueError('Reconstruction produced invalid or empty image values.')


def run_target(config, archive, output_dir=None, default_parent=None):
    """Joint native-window RL with the mean 2D effective PSF. Returns (result, output directory)."""
    sources, target = archive.select_sources(config.source_id, config.radius)
    tables, hashes = {}, {}
    for row in sources:
        sid = int(row['source_id'])
        tables[sid], hashes[str(sid)] = archive.epoch_table(sid, float(row['ra']), float(row['dec']))
    print(f'Preparing joint reconstruction of {len(tables)} source(s) …', flush=True)
    records, audit, duplicates = epoch_images.prepare_native_windows(tables, include_2d=True)

    ra, dec = float(target['ra']), float(target['dec'])
    settings = dict(config=asdict(config), source_ids=[int(x) for x in sources['source_id']],
                    ra_deg=ra, dec_deg=dec, epoch_sha256=hashes,
                    model='native Rowell Figure 4 G0 mean 2D ePSF; native 1D and 2D AF windows',
                    background='known additive Gaia IPD background',
                    implementation_sha256=_code_hashes(epoch_images, helpers, psf, rl))
    output = _output_directory(settings, output_dir,
        default_parent or archive.cache_dir/'reconstructions'/str(config.source_id))
    write_table(sources, output/'sources.ecsv')
    write_table(audit, output/'selection.ecsv')
    write_table(duplicates, output/'duplicates.ecsv')
    selected = {p['source_id'] for p in records} | set(duplicates['source_id'])
    if not records or selected != set(tables):
        raise ValueError(f'No usable native AF windows for source(s) {sorted(set(tables)-selected)}; '
                         f'see {output/"selection.ecsv"} for quality cuts. '
                         'Joint reconstruction requires usable data for every selected source.')

    result = rl.reconstruct_native_psf2d(records, ra, dec, fov=config.fov, pixel_size=config.pixel_size,
        n_iter=config.iterations, smooth_sigma_pix=config.smooth_sigma, cache_dir=output/'operator')
    _check_image(result['image'])
    saving.save(result, output, title=str(config.source_id), fov=config.fov,
        pixel_size=config.pixel_size, method=config.method,
        header=dict(SRCID=str(config.source_id), NITER=int(result['iterations']), BUNIT='relative',
                    RA_REF=ra, DEC_REF=dec,
                    HISTORY='Joint native geometry; illustrative mean PSF; relative morphology.'))
    return result, output


def run_simulation(config, output_dir=None, default_parent=None):
    """Simulate a scene's transits and reconstruct them. Returns (result, output directory)."""
    sources = config.sources()
    angles = np.asarray(config.scan_angles(), float)
    scene = {name: np.asarray(sources[name]).tolist()
             for name in ('source_id', 'ra', 'dec', 'phot_g_mean_flux')}
    settings = dict(config=asdict(config), scene=scene, scan_angles_rad=angles.tolist(),
                    implementation_sha256=_code_hashes(faststack, fbp, helpers, noise, psf, rl, simulation))
    output = _output_directory(settings, output_dir,
                               default_parent or Path('output')/type(config).__name__)

    scans = simulation.simulate_scans(sources, scene['source_id'][0], angles, n_ccd=config.n_ccd,
        add_noise=config.add_noise, rng=np.random.default_rng(config.seed),
        radius_arcsec=max(1., config.fov))
    grid = dict(fov=config.fov, pixel_size=config.pixel_size)
    if config.method == 'fbp':
        image = fbp.filtered_back_projection(scans, angles, **grid)
    elif config.method == 'faststack':
        image = faststack.faststack(scans, angles, **grid)
    else:
        image = rl.reconstruct_from_scans(scans, angles, n_iter=config.iterations, method=config.method,
            smooth_sigma_pix=config.smooth_sigma, tv_weight=config.tv_weight, **grid)
    _check_image(image)
    result = dict(image=image, scans=scans, scan_angles=angles)
    saving.save(result, output, title=type(config).__name__, fov=config.fov,
                pixel_size=config.pixel_size, method=config.method)
    return result, output
