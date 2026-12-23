"""Filtered backprojection of native epoch profiles."""

import numpy as np

def reconstruct_epoch(profiles, fov=1.6, pixel_size=.02, filter_name='ramp'):
    """Ram-Lak FBP of registered, variable-length native collapsed AL profiles.

    Each CCD keeps its native AL spacing, registration and AC footprint, without
    resampling onto a common AL grid.
    Subtract the supplied normalized background before filtering; retain signed
    results. Periodic angular trapezoid weights are shared by exact duplicate
    scan axes. No coverage renormalization or PSF deconvolution is applied.
    """
    if not profiles or filter_name not in ('ramp', 'hann'):
        raise ValueError('Require profiles and a ramp or hann filter.')
    if not np.isfinite([fov, pixel_size]).all() or min(fov, pixel_size) <= 0:
        raise ValueError('Require positive finite field and pixel size.')
    n_side = int(round(fov/pixel_size))
    if n_side < 2 or not np.isclose(n_side*pixel_size, fov):
        raise ValueError('fov must be an integer multiple of pixel_size.')
    coords = (np.arange(n_side)+.5)*pixel_size-fov/2
    east, north = np.meshgrid(coords, coords)
    angles = np.deg2rad([p['angle'] for p in profiles])
    if not np.isfinite(angles).all():
        raise ValueError('Nonfinite scan angle.')
    axes, groups = np.unique(angles % np.pi, return_inverse=True)
    gaps = np.diff(np.r_[axes, axes[0]+np.pi])
    weights = ((gaps+np.roll(gaps, 1))/2)[groups]/np.bincount(groups)[groups]
    image = np.zeros((n_side, n_side))
    coverage = np.zeros_like(image)
    for p, angle, weight in zip(profiles, angles, weights):
        observed, background = np.asarray(p['observed'], float), np.asarray(p['background'], float)
        spacing, centre = float(p['scale']), float(p['centre'])
        if (observed.ndim != 1 or observed.size < 2 or observed.shape != background.shape
                or not np.isfinite(observed).all() or not np.isfinite(background).all()
                or not np.isfinite([spacing, centre]).all() or spacing <= 0):
            raise ValueError('Require finite collapsed profiles and native AL geometry.')
        signal = observed-background
        n_al = signal.size
        n_fft = max(64, 1 << (2*n_al-1).bit_length())
        lag = np.arange(n_fft)
        lag = np.minimum(lag, n_fft-lag)
        kernel = np.zeros(n_fft)
        kernel[0] = .25
        odd = lag % 2 == 1
        kernel[odd] = -1/(np.pi*lag[odd])**2
        ramp = np.fft.rfft(kernel).real/spacing
        if filter_name == 'hann':
            ramp *= (1+np.cos(2*np.pi*np.fft.rfftfreq(n_fft)))/2
        filtered = np.fft.irfft(np.fft.rfft(signal/spacing, n=n_fft)*ramp, n=n_fft)[:n_al]
        sample_centres = (np.arange(n_al)-centre)*spacing
        al = east*np.sin(angle)+north*np.cos(angle)
        ac = -east*np.cos(angle)+north*np.sin(angle)
        inside = (al >= sample_centres[0]) & (al <= sample_centres[-1])
        if 'ac_centre' in p:
            ac_scale, ac_centre, n_ac = float(p['ac_scale']), float(p['ac_centre']), int(p['n_ac'])
            if not np.isfinite([ac_scale, ac_centre]).all() or ac_scale <= 0 or n_ac < 1:
                raise ValueError('Invalid native AC geometry.')
            inside &= (ac >= (-ac_centre-.5)*ac_scale) & (ac < (n_ac-ac_centre-.5)*ac_scale)
        else:
            inside &= np.abs(ac-p.get('ac_offset', 0.)) <= 2.12/2
        image += weight*np.interp(al.ravel(), sample_centres, filtered,
                                  left=0., right=0.).reshape(image.shape)*inside
        coverage += weight*inside
    return dict(image=image*pixel_size**2, coverage=coverage, coords=coords,
                angular_weights=weights, n_profiles=len(profiles))
