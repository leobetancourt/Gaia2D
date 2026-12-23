"""Filtered backprojection for simulated scans and native epoch profiles."""

import numpy as np
from gaia2d.common.helpers import (
    AC_WINDOW_ARCSEC,
    AL_SAMPLE_ARCSEC,
    N_AL,
)


def filtered_back_projection(scans, scan_angles, *, fov=1.0, pixel_size=0.025,
                             n_al=N_AL, delta_eta=AL_SAMPLE_ARCSEC,
                             ac_window_arcsec=AC_WINDOW_ARCSEC,
                             filter_name="ramp"):
    """Inverse Radon reconstruction, returned as flux per output pixel.

    Input shape is (n_scans, n_ccd, n_al), in flux per AL sample. Angles
    are radians from north towards east, as in ``faststack``; distances
    are arcseconds. CCD profiles are averaged, not summed. Projections at
    opposite angles are reversed and combined, then integrated using
    periodic angular trapezoid weights on [0, pi) to handle uneven spacing.

    A zero-padded FFT applies the discrete Ram-Lak filter (``"ramp"``),
    optionally tapered by a Hann window (``"hann"``). Linear interpolation
    backprojects the filtered profiles onto pixel centres. Negative values
    from noise/ringing are retained. All input samples must be finite;
    subtract any known background before calling this method.

    Classical FBP assumes complete line integrals and adequate angular and
    AL coverage. Gaia's finite windows violate this assumption for sources
    outside the window, producing truncation artefacts. AC clipping only
    limits where each projection contributes; it cannot correct these
    artefacts. Set ``ac_window_arcsec=None`` for ordinary full-line FBP.
    No per-pixel coverage renormalization or PSF deconvolution is applied.
    """


    scans = np.asarray(scans, dtype=float)
    angles = np.asarray(scan_angles, dtype=float)
    if scans.ndim != 3 or min(scans.shape) == 0:
        raise ValueError("scans must have nonempty shape (n_scans, n_ccd, n_al)")
    if not isinstance(n_al, (int, np.integer)) or n_al < 2 or scans.shape[2] != n_al:
        raise ValueError("n_al must be an integer >= 2 matching scans.shape[2]")
    if angles.shape != (scans.shape[0],) or not np.all(np.isfinite(angles)):
        raise ValueError("scan_angles must contain one finite angle per scan")
    if not np.all(np.isfinite(scans)):
        raise ValueError("scans must contain only finite samples")
    if not all(np.isfinite(x) and x > 0 for x in (fov, pixel_size, delta_eta)):
        raise ValueError("fov, pixel_size and delta_eta must be finite and positive")
    if ac_window_arcsec is not None and not (
        np.isfinite(ac_window_arcsec) and ac_window_arcsec > 0
    ):
        raise ValueError("ac_window_arcsec must be positive and finite, or None")
    if filter_name not in ("ramp", "hann"):
        raise ValueError("filter_name must be 'ramp' or 'hann'")
    n_side = int(round(fov / pixel_size))
    if n_side < 1:
        raise ValueError("fov / pixel_size must round to at least one pixel")

    profiles = scans.mean(axis=1)
    # Radon symmetry: p(t, theta + pi) = p(-t, theta).
    wrapped = np.remainder(angles, 2 * np.pi)
    reverse = wrapped >= np.pi
    profiles[reverse] = profiles[reverse, ::-1]
    angles = np.remainder(wrapped, np.pi)
    unique_angles, groups = np.unique(angles, return_inverse=True)
    combined = np.zeros((unique_angles.size, n_al))
    np.add.at(combined, groups, profiles)
    combined /= np.bincount(groups)[:, None]
    gaps = np.diff(np.r_[unique_angles, unique_angles[0] + np.pi])
    angular_weights = (gaps + np.roll(gaps, 1)) / 2

    # Sample flux / AL width approximates the continuous line integral.
    # Discrete ramp impulse response: h[0]=1/4, h[odd]=-1/(pi*k)^2.
    # Its Fourier transform approaches |frequency| in cycles/sample.
    n_fft = max(64, 1 << (2 * int(n_al) - 1).bit_length())
    lag = np.arange(n_fft)
    lag = np.minimum(lag, n_fft - lag)
    kernel = np.zeros(n_fft)
    kernel[0] = 0.25
    odd = lag % 2 == 1
    kernel[odd] = -1 / (np.pi * lag[odd]) ** 2
    ramp = np.fft.rfft(kernel).real / delta_eta
    if filter_name == "hann":
        ramp *= (1 + np.cos(2 * np.pi * np.fft.rfftfreq(n_fft))) / 2
    spectrum = np.fft.rfft(combined / delta_eta, n=n_fft, axis=1)
    filtered = np.fft.irfft(spectrum * ramp, n=n_fft, axis=1)[:, :n_al]

    centers = np.linspace(-fov / 2, fov / 2, n_side, endpoint=False) + pixel_size / 2
    east, north = np.meshgrid(centers, centers)
    sample_centers = (np.arange(n_al) - (n_al - 1) / 2) * delta_eta
    image = np.zeros((n_side, n_side))
    for psi, profile, weight in zip(unique_angles, filtered, angular_weights):
        eta = east * np.sin(psi) + north * np.cos(psi)
        contribution = np.interp(eta.ravel(), sample_centers, profile,
                                 left=0.0, right=0.0).reshape(image.shape)
        if ac_window_arcsec is not None:
            ac = east * np.cos(psi) - north * np.sin(psi)
            contribution *= np.abs(ac) <= ac_window_arcsec / 2
        image += weight * contribution
    return image * pixel_size ** 2


def reconstruct_epoch(profiles, fov=1.6, pixel_size=.02, filter_name='ramp'):
    """Ram-Lak FBP of registered, variable-length native collapsed AL profiles.

    Extends gaia2d.filtered_back_projection to each CCD's native AL spacing,
    fitted peak and AC footprint without resampling onto a common AL grid.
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
            inside &= np.abs(ac) <= 2.12/2
        image += weight*np.interp(al.ravel(), sample_centres, filtered,
                                  left=0., right=0.).reshape(image.shape)*inside
        coverage += weight*inside
    return dict(image=image*pixel_size**2, coverage=coverage, coords=coords,
                angular_weights=weights, n_profiles=len(profiles))
