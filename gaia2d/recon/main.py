"""Combine the windows of one or more sources and reconstruct them on one sky grid."""
from collections import Counter

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
from scipy.sparse import csr_array, diags

from gaia2d.instrument import epoch_images
from gaia2d.instrument.empirical_lsf import EmpiricalLSF
from gaia2d.recon import faststack, fbp, osem, rl

METHODS = ('rl', 'os_em', 'admm_tv', 'fbp', 'faststack')
PSFS = ('empirical', 'mean2d', 'none')


def shift_profile(p, east, north):
    """Move a profile's origin to the point at (-east, -north) arcsec from it, in place.

    In the new frame the old origin lies at (east, north).
    """
    psi = np.deg2rad(p['angle'])
    al = east*np.sin(psi)+north*np.cos(psi)
    ac = -east*np.cos(psi)+north*np.sin(psi)
    p['centre'] -= al/p['scale']
    p['ac_offset'] = p.get('ac_offset', 0.)+ac
    if 'ac_centre' in p:
        p['ac_centre'] -= ac/p['ac_scale']


def plausible(motion):
    """Whether fitted motion could be real: component inside the window, parallax not absurd."""
    return motion is None or (np.hypot(motion['dra'], motion['ddec']) < 350 and -20 < motion['parallax'] < 800
                              and np.hypot(motion['pmra'], motion['pmdec']) < 11000)


def mark_repeated_samples(profiles, tables):
    """Give each profile a ``keep`` mask that drops samples already read out in another window.

    Neighbouring sources can be assigned the same detector pixels. A sample repeats an
    earlier one if its absolute TDI time, FoV, CCD, gate and AC position match and its
    value agrees. Partially overlapping (AC-shifted) samples are correlated but kept.
    """
    seen, repeated = {}, 0
    for p in profiles:
        row, af, tid = tables[p['source_id']][p['row']], p['af'], p['transit_id']
        raw = np.asarray(p['profile'], float)
        keep = np.ones(raw.size, bool)
        time = (4096*((tid >> 17) & 0x3ffffffffff)+int(row['res_ref_time'])
                + 19656*(int(row['al_win_coord'][af])+16384))
        where = ((tid >> 15) & 3, int(row['ccd_row']), af, p['gate'] & 15,
                 (tid & 0xfff)+int(row['ac_win_coord'][af]))
        for i, value in enumerate(raw):
            key = (time+19656*i, *where)
            if key in seen and np.isclose(value, seen[key], rtol=1e-6, atol=1e-3):
                keep[i] = False
            else:
                seen[key] = value
        p['keep'] = keep
        repeated += int((~keep).sum())
    return repeated


def prepare_profiles(tables, target_id, *, motion='fit', astrometry=None):
    """Selected AL profiles of every source, in the target's frame.

    tables: {source_id: DR4 epoch-image table}. Each source is registered with Gaia's
    absolute sample positions and its own motion, then moved to its place relative to the
    target at the reference epoch. motion:
      'fit'   motion fitted to the windows' peaks; the image origin is the target's brightest
              component. Falls back to 'gaia' where the fit is implausible, which happens
              when neighbours dominate many windows.
      'gaia'  catalogue values, astrometry[source_id] = dict(pmra, pmdec, parallax)
      None    no motion (galaxies, quasars)
    With 'gaia' and None the origin is the target's catalogue position.
    Returns (profiles, audit of all windows, summary with one row per source).
    """
    per_source, audits, motions, origins = {}, [], {}, {}
    for sid, table in tables.items():
        windows = epoch_images.collect_windows(table)
        catalogue = (astrometry or {}).get(sid)
        samples, audit = epoch_images.prepare_native_samples(
            windows, motion=catalogue if motion == 'gaia' else motion)
        if motion == 'fit' and not plausible(audit.meta['motion']):
            print(f'Implausible motion fit for {sid}; using Gaia catalogue values.', flush=True)
            samples, audit = epoch_images.prepare_native_samples(windows, motion=catalogue)
        profiles = []
        for p in epoch_images.collapse_native_samples(samples):
            if (p['transit_id'] >> 15) & 3 in (0, 1):
                profiles.append(dict(p, source_id=sid))
            else:
                row = (audit['transit_id'] == p['transit_id']) & (audit['af'] == p['af'])
                audit['selected'][row] = False
        per_source[sid] = profiles
        motions[sid] = audit.meta['motion'] or {}
        audit.meta.clear()
        audit.add_column(np.full(len(audit), sid), name='source_id', index=0)
        audits.append(audit)
        origins[sid] = SkyCoord(float(table['ra0'][0])*u.deg, float(table['dec0'][0])*u.deg)

    def component(sid):         # brightest component relative to ra0/dec0 [arcsec]
        return np.array([motions[sid].get('dra', 0.), motions[sid].get('ddec', 0.)])/1000.

    everything, summary = [], []
    for sid, profiles in per_source.items():
        if sid == target_id:
            shift = np.zeros(2)
        else:
            offset = np.array([x.to_value(u.arcsec) for x in origins[target_id].spherical_offsets_to(origins[sid])])
            shift = offset+component(sid)-component(target_id)
            for p in profiles:
                shift_profile(p, *shift)
        everything += profiles
        summary.append(dict(source_id=sid, east_arcsec=shift[0], north_arcsec=shift[1],
                            n_windows=len(profiles), n_transits=len({p['transit_id'] for p in profiles}),
                            **{k: float(motions[sid].get(k, 0.)) for k in ('dra', 'ddec', 'pmra', 'pmdec', 'parallax')}))
    if len(tables) > 1:
        mark_repeated_samples(everything, tables)
    return everything, vstack(audits, metadata_conflicts='silent'), Table(rows=summary)


def empirical_response(profiles, tables, colours, magnitudes):
    """response_fn for the RL operators: each window uses the LSF of the source it was assigned to."""
    lsfs = {}
    for sid in {p['source_id'] for p in profiles}:
        lsfs[sid] = EmpiricalLSF(tables[sid], colours[sid], magnitudes[sid]).prepare(
            [p for p in profiles if p['source_id'] == sid])
    return lambda p, offsets_mas: lsfs[p['source_id']](p, offsets_mas)


def footprint(profiles, fov, pixel_size, min_ccds):
    """Pixels inside the windows of at least ``min_ccds`` CCDs.

    Pixels seen only through the LSF wings are barely constrained, and RL piles flux there.
    """
    geometric = rl.build_epoch_A(profiles, fov, pixel_size)[0]
    support = np.asarray(geometric.T @ np.ones(geometric.shape[0])).ravel() >= min_ccds
    if not support.any():
        raise ValueError(f'No pixel is covered by {min_ccds} CCDs; lower min_ccds.')
    return support


def _admm_with_lsf(profiles, response_fn, support, *, fov, pixel_size, iterations, tv_weight, stack):
    build = rl.build_psf_A_stacked if stack else rl.build_psf_A
    operator, raw, background, coords, _ = build(profiles, fov, pixel_size, response_fn=response_fn)
    projection = csr_array(operator.projection @ diags(support.astype(float)))
    projection.eliminate_zeros()
    operator = rl.FactoredALProjection(operator.response, projection)
    diagonal = np.zeros(operator.shape[1])
    for start in range(0, operator.shape[0], 64):       # diag(A.T A) without forming A at once
        block = csr_array(operator.response[start:start+64] @ projection)
        diagonal += np.asarray(block.power(2).sum(axis=0)).ravel()
    observed = raw-background
    image, info = rl.ADMM_TV(observed, operator, len(coords), n_iter=iterations, tv_weight=tv_weight,
                             weighted_normal_diag=diagonal, return_info=True)
    side = len(coords)
    return dict(image=image.reshape(side, side), coords=coords, observed=observed, predicted=operator @ image,
                rms=info['rms'], iterations=info['n_iter'], converged=info['converged'],
                coverage=(operator.T @ np.ones(observed.size)).reshape(side, side))


def linear_system(profiles, response_fn, *, fov, pixel_size, stack, min_ccds):
    """(A, background-subtracted samples, transit of each row, image coordinates), as RL uses them."""
    if response_fn is not None:
        build = rl.build_psf_A_stacked if stack else rl.build_psf_A
        full, raw, background, coords, _ = build(profiles, fov, pixel_size, response_fn=response_fn)
        support = footprint(profiles, fov, pixel_size, min_ccds)
        A = rl.FactoredALProjection(full.response, csr_array(full.projection @ diags(support.astype(float))))
        return A, raw-background, full.row_transit, coords
    A, raw, background, coords, covered = rl.build_epoch_A(profiles, fov, pixel_size)
    data = raw-background
    transit = np.concatenate([np.full(np.size(p['observed']), int(p['transit_id'])) for p in profiles])[covered]
    if stack:
        S = rl._stacking_matrix(profiles, covered)
        A, data, transit = csr_array(S @ A), S @ data, transit[S.indices[S.indptr[:-1]]]
    return A, data, transit, coords


def ordered_subsets_em(profiles, response_fn, *, fov, pixel_size, iterations, smooth_sigma, subsets, stack,
                       min_ccds, callback=None):
    A, data, transit, coords = linear_system(profiles, response_fn, fov=fov, pixel_size=pixel_size, stack=stack,
                                             min_ccds=min_ccds)
    groups = osem.ordered_subsets(transit, {int(p['transit_id']): p['angle'] for p in profiles}, subsets)
    side = len(coords)
    image, info = osem.OS_EM(data, A, side, groups, iterations, smooth_sigma_pix=smooth_sigma, callback=callback)
    return dict(image=image.reshape(side, side), coords=coords, observed=data, predicted=A @ image,
                rms=info['rms'], iterations=iterations, subsets=len(groups),
                coverage=(A.T @ np.ones(data.size)).reshape(side, side))


def solve(profiles, *, method='rl', response_fn=None, fov=3., pixel_size=.02, iterations=200,
          smooth_sigma=0., tv_weight=.01, stack=True, min_ccds=5, subsets=10):
    """Reconstruct prepared profiles. ``response_fn=None`` means no LSF in the forward model."""
    if not profiles:
        raise ValueError('No usable windows.')
    grid = dict(fov=fov, pixel_size=pixel_size)
    if method in ('fbp', 'faststack'):
        # These combine sample values directly, so gated windows are put on the full-exposure scale.
        profiles = [dict(p, observed=p['observed']/p['exposure_ratio'],
                         background=p['background']/p['exposure_ratio'], exposure_ratio=1.) for p in profiles]
        solver = fbp.reconstruct_epoch if method == 'fbp' else faststack.faststack_epoch
        return solver(profiles, **grid)
    if method == 'admm_tv':
        # tv_weight is defined for windows of unit net charge, so scale the data and undo it after.
        charge = float(np.median([(p['observed']-p['background']).sum() for p in profiles]))
        profiles = [dict(p, observed=p['observed']/charge, background=p['background']/charge) for p in profiles]
        if response_fn is None:
            result = rl.reconstruct_epoch(profiles, **grid, n_iter=iterations, method='admm_tv', tv_weight=tv_weight)
        else:
            result = _admm_with_lsf(profiles, response_fn, footprint(profiles, fov, pixel_size, min_ccds), **grid,
                                    iterations=iterations, tv_weight=tv_weight, stack=stack)
        for key in ('image', 'observed', 'predicted', 'rms'):
            result[key] = np.asarray(result[key])*charge
        return result
    if method == 'os_em':
        return ordered_subsets_em(profiles, response_fn, **grid, iterations=iterations, smooth_sigma=smooth_sigma,
                                  subsets=subsets, stack=stack, min_ccds=min_ccds)
    options = dict(grid, n_iter=iterations, smooth_sigma_pix=smooth_sigma)
    if response_fn is None:
        return (rl.reconstruct_epoch_stacked if stack else rl.reconstruct_epoch)(profiles, **options)
    solver = rl.reconstruct_psf_stacked if stack else rl.reconstruct_psf
    return solver(profiles, **options, response_fn=response_fn,
                  support=footprint(profiles, fov, pixel_size, min_ccds))


def rejection_summary(audit, source_id):
    reasons = Counter(str(r) for r in audit['reason'][audit['source_id'] == source_id] if str(r))
    return ', '.join(f'{reason}: {n}' for reason, n in reasons.most_common(3)) or 'no windows'
