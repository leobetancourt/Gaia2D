"""Faststack reconstruction and native detector-image coaddition."""

import numpy as np
from astropy.table import (
    Table,
)
from gaia2d.instrument.epoch_images import (
    gate_exposure_seconds,
)


def stack_native_images(samples, fov=2., pixel_size=.02):
    """Plain sky coadd of native 2D windows using exact polygon overlap areas.

    Each detector pixel is uniform within its native rectangle, registered at
    the AL/AC peak and rotated using Gaia's directed scan convention. Raw signed
    background-subtracted electrons, NOT CCD-normalized RL measurements, are
    redistributed with weight overlap_area/input_pixel_area (flux conservation).
    Effective exposure adds t_gate*overlap_area/output_pixel_area. Dividing the
    accumulated electrons by this map gives electrons/s per output sky pixel.
    No PSF deconvolution or iteration is performed. Partial edge pixels estimate
    a full-pixel rate; accumulated electrons retain the exact flux accounting.
    """

    import shapely

    records = [p for p in samples if p['values'].ndim == 2]
    if not records:
        raise ValueError('No native 2D windows to stack.')
    n_side = int(round(fov/pixel_size))
    if n_side < 2 or not np.isclose(n_side*pixel_size, fov):
        raise ValueError('fov must be a positive integer multiple of pixel_size.')
    coords = (np.arange(n_side)+.5)*pixel_size-fov/2
    east, north = np.meshgrid(coords, coords)
    e, n = east.ravel(), north.ravel()
    area_out = pixel_size**2
    boxes = shapely.box(e-pixel_size/2, n-pixel_size/2,
                        e+pixel_size/2, n+pixel_size/2)
    electrons = np.zeros(e.size)
    exposure = np.zeros(e.size)
    coverage = np.zeros(e.size)
    audit = []
    for p in records:
        raw = np.asarray(p['values'], dtype=float)
        if not np.all(np.isfinite(raw)):
            raise ValueError('Stack input contains nonfinite native pixels.')
        time_s = gate_exposure_seconds(p['gate'])
        background = p['background']*p['net_electrons']
        charge = (raw-background).ravel(order='C')  # Keep signed noise values.
        n_ac, n_al = raw.shape
        da, dc = p['scale'], p['ac_scale']
        if not np.isfinite(da*dc) or da <= 0 or dc <= 0:
            raise ValueError('Positive native AL/AC scales are required.')
        theta = np.deg2rad(p['angle'])
        sine, cosine = np.sin(theta), np.cos(theta)
        al = e*sine+n*cosine
        ac = -e*cosine+n*sine
        radius = pixel_size/2*(abs(sine)+abs(cosine))
        a0 = np.floor((al-radius)/da+p['centre']+.5).astype(int)
        a1 = np.floor((al+radius)/da+p['centre']+.5).astype(int)
        c0 = np.floor((ac-radius)/dc+p['ac_centre']+.5).astype(int)
        c1 = np.floor((ac+radius)/dc+p['ac_centre']+.5).astype(int)
        intersects = (a1 >= 0) & (a0 < n_al) & (c1 >= 0) & (c0 < n_ac)
        interior = intersects & (a0 == a1) & (c0 == c1)
        contribution = np.zeros(e.size)
        fractions = np.zeros(e.size)
        # Fast path: an output pixel lies wholly within one detector pixel.
        j = np.flatnonzero(interior)
        contribution[j] = charge[c0[j]*n_al+a0[j]]*area_out/(da*dc)
        fractions[j] = 1.
        boundary = np.flatnonzero(intersects & ~interior)
        if boundary.size:
            # Native pixel corners, in (AC, AL) C-order, rotated onto the sky.
            aa, cc = np.meshgrid((np.arange(n_al)-p['centre'])*da,
                                  (np.arange(n_ac)-p['ac_centre'])*dc)
            corner_a = aa.ravel()[:, None]+np.array([-.5, .5, .5, -.5])*da
            corner_c = cc.ravel()[:, None]+np.array([-.5, -.5, .5, .5])*dc
            vertices = np.stack((corner_a*sine-corner_c*cosine,
                                 corner_a*cosine+corner_c*sine), axis=-1)
            polygons = shapely.polygons(vertices)
            out_index, detector_index = [], []
            for ai in range(int(np.max(a1[boundary]-a0[boundary]))+1):
                for ci in range(int(np.max(c1[boundary]-c0[boundary]))+1):
                    ia, ic = a0[boundary]+ai, c0[boundary]+ci
                    valid = ((ia <= a1[boundary]) & (ic <= c1[boundary])
                             & (ia >= 0) & (ia < n_al) & (ic >= 0) & (ic < n_ac))
                    out_index.append(boundary[valid])
                    detector_index.append(ic[valid]*n_al+ia[valid])
            j = np.concatenate(out_index)
            k = np.concatenate(detector_index)
            overlap = shapely.area(shapely.intersection(boxes[j], polygons[k]))
            contribution += np.bincount(j, weights=charge[k]*overlap/(da*dc), minlength=e.size)
            fractions += np.bincount(j, weights=overlap/area_out, minlength=e.size)
        if np.max(fractions) > 1.+1.e-8:
            raise ValueError('Overlapping native footprints within a CCD window.')
        electrons += contribution
        coverage += fractions
        exposure += time_s*fractions
        audit.append((p.get('transit_id', -1), p.get('af', -1), p['gate'] & 15,
                      time_s, float(charge.sum()), float(contribution.sum())))
    rate = np.divide(electrons, exposure, out=np.full_like(electrons, np.nan), where=exposure > 0)
    return dict(rate=rate.reshape(n_side, n_side), accumulated_electrons=electrons.reshape(n_side, n_side),
                effective_exposure_s=exposure.reshape(n_side, n_side),
                coverage=coverage.reshape(n_side, n_side), coords=coords,
                n_windows=len(records), output_pixel_area_arcsec2=area_out), Table(
                    rows=audit, names=['transit_id', 'af', 'gate', 'nominal_exposure_s',
                                       'input_net_electrons', 'projected_net_electrons'])


def faststack_epoch(profiles, fov=2., pixel_size=.02, alpha=.05):
    """Harrison (2011) faststack for real epoch-image CCD profiles.

    Weighting follows eqs. 1-3 of the paper; each CCD keeps its own scan
    angle, AL sample scale, peak registration and AC footprint, taken from the
    same projector as the RL reconstruction (``rl.build_epoch_A``). Sample values
    are the background-subtracted, per-CCD-normalized profiles that RL uses, so
    the two images are directly comparable. Base weight of a sample is 1/n_s,
    n_s = number of image-pixel centres inside it. Values keep sample units and
    may be negative where the background subtraction leaves negative samples.
    """
    from gaia2d.recon.rl import build_epoch_A
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    matrix, raw, background, coords, covered_rows = build_epoch_A(profiles, fov, pixel_size)
    values = np.asarray(raw - background, dtype=float)
    counts = np.asarray(matrix.sum(axis=1)).ravel()
    columns = matrix.tocsc()
    n_pix = len(coords)**2
    image = np.zeros(n_pix)
    n_samples = np.zeros(n_pix, dtype=int)
    for p in range(n_pix):
        rows = columns.indices[columns.indptr[p]:columns.indptr[p+1]]
        if rows.size == 0:
            continue
        q, weights = values[rows], 1.0/counts[rows]
        finite = np.isfinite(q)
        q, weights = q[finite], weights[finite]
        if q.size == 0:
            continue
        order = np.argsort(q, kind="stable")
        q, weights = q[order], weights[order]
        n_low = max(1, int(np.floor(alpha*q.size)))
        r0 = np.average(q[:n_low], weights=weights[:n_low])
        tail = q[n_low:]
        if r0 == 0:
            weights[n_low:] *= np.where(tail == 0, np.e, 0.0)
        else:
            with np.errstate(over="ignore", under="ignore"):
                weights[n_low:] *= np.exp(1.0 - (tail/r0)**2)
        image[p] = np.average(q, weights=weights) if weights.sum() > 0 else 0.0
        n_samples[p] = q.size
    side = len(coords)
    return dict(image=image.reshape(side, side), coords=coords, method='faststack',
                alpha=alpha, coverage=n_samples.reshape(side, side).astype(float),
                rms=np.array([np.nan]), iterations=0, observed=values,
                matrix_shape=np.array(matrix.shape), covered_rows=covered_rows)
