"""Shared Gaia CCD noise model; input/output rates are electrons per second.

``source_shot_gain`` multiplies source photon variance, preserving mean flux.
``calib_floor`` is independent fractional source-gain scatter per CCD, shared
by all samples of that CCD. Background photon noise and read noise are separate.
"""

import numpy as np

CCD_EXPOSURE_TIME_S = 4.42
GAIA_AF_READ_NOISE_E = 5.0  # electrons RMS per output AL sample
GAIA_AF_BACKGROUND_E_PER_PIXEL_S = 10.
AC_PIXELS_PER_SAMPLE = 12
DEFAULT_SOURCE_SHOT_GAIN = 2.0
DEFAULT_CALIB_FLOOR = 0.0033


def background_per_sample(rate_e_per_pixel_s=GAIA_AF_BACKGROUND_E_PER_PIXEL_S,
                          n_ac_pixels=AC_PIXELS_PER_SAMPLE):
    """Physical-pixel background rate -> e-/s per binned AL sample."""
    return float(rate_e_per_pixel_s) * int(n_ac_pixels)


DEFAULT_BACKGROUND_PER_SAMPLE = background_per_sample()
NOISE_MODEL = "source_gain_poisson_ccd_fractional"
NOISE_MODEL_VERSION = 2


def saved_noise_matches(saved, exposure_time_s, background=0., read_noise=0.,
                        calib_floor=DEFAULT_CALIB_FLOOR,
                        source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN):
    """Reject legacy runs and runs with different detector/gain/floor settings."""
    return (str(saved.get("noise_model", "")) == NOISE_MODEL
            and int(saved.get("noise_model_version", 0)) == NOISE_MODEL_VERSION
            and np.isclose(float(saved.get("source_shot_gain", np.nan)), source_shot_gain)
            and np.isclose(float(saved.get("calib_floor", np.nan)), calib_floor)
            and np.isclose(float(saved.get("ccd_exposure_time_s", np.nan)), exposure_time_s)
            and np.allclose(np.asarray(saved.get("background_rate_e_per_s", np.nan)), background)
            and np.isclose(float(saved.get("read_noise_e", np.nan)), read_noise))


def validate_noise_parameters(exposure_time_s, background=0., read_noise=0.,
                              calib_floor=DEFAULT_CALIB_FLOOR,
                              source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN):
    if not np.isfinite(exposure_time_s) or exposure_time_s <= 0:
        raise ValueError("CCD exposure time must be finite and positive")
    if not np.isfinite(read_noise) or read_noise < 0:
        raise ValueError("Read noise must be finite and nonnegative, in electrons per sample")
    if np.any(~np.isfinite(background)) or np.any(np.asarray(background) < 0):
        raise ValueError("Background must be finite and nonnegative, in electrons/s per sample")
    if not np.isfinite(calib_floor) or calib_floor < 0:
        raise ValueError("Calibration floor must be finite and nonnegative (fraction per CCD)")
    if not np.isfinite(source_shot_gain) or source_shot_gain <= 0:
        raise ValueError("Source shot-noise variance gain must be finite and positive")


def sample_ccd_flux(flux_rate, n_ccd=8, *, exposure_time_s=CCD_EXPOSURE_TIME_S,
                    background=0., read_noise=0., add_noise=True, rng=None,
                    subtract_background=True, calib_floor=DEFAULT_CALIB_FLOOR,
                    source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN):
    """Draw independent CCD profiles with source overdispersion and shared gain.

    For each CCD k, gamma_k = 1 + Normal(0, calib_floor), clipped at zero.
    For each sample i, with nonnegative source rate s_i and background B_i:

        source_e = g * Poisson(t * gamma_k * s_i / g)
        y_ki = (source_e + Poisson(t * B_i) + Normal(0, R)) / t - B_i

    Thus E[y_i] = s_i (up to negligible gain clipping for small floors), and
    Cov(y_i, y_j) = delta_ij * D_i + c_i * c_j, where
    D_i = (g*s_i + B_i)/t + (R/t)**2 and c_i = calib_floor*s_i.
    Gain 2 doubles source variance (SD x sqrt(2)); it does not double flux,
    background variance or read-noise variance. Gain 1 and floor 0 recover
    ordinary Poisson source counting. This empirical gain is dimensionless.

    Background's mean is removed unless subtract_background=False. Read noise
    is electrons RMS per output sample, applied once per read, not per TDI line.
    Low-level background/read defaults remain zero; simulation entry points
    normally supply DEFAULT_BACKGROUND_PER_SAMPLE and GAIA_AF_READ_NOISE_E.
    A single CCD gain scales the entire supplied source profile, including a
    multi-source scene when passed as a summed profile.

    Metadata sample_noise_sigma_flux is the MARGINAL sample SD, including the
    fractional floor. Use sample_detector_sigma_flux for independent pixel-fit
    weights; sample_common_mode_sigma_flux gives the correlated rank-one factor.
    For a known total input flux F, its additional fitted-flux variance is
    (calib_floor*F)**2. Do not treat the floor as independent pixel noise.

    Negative template bins are clipped only for expected photon counts, and
    counted in metadata. add_noise=False preserves the original profile (plus
    background if requested), consumes no RNG state, and reports zero errors.
    """
    validate_noise_parameters(exposure_time_s, background, read_noise, calib_floor, source_shot_gain)
    flux = np.asarray(flux_rate, float)
    if flux.ndim != 1 or not flux.size or not np.all(np.isfinite(flux)):
        raise ValueError("Source profile must be a finite, nonempty 1D array")
    if not isinstance(n_ccd, (int, np.integer)) or n_ccd <= 0:
        raise ValueError("Number of CCDs must be a positive integer")
    background = np.broadcast_to(np.asarray(background, float), flux.shape)
    source = np.clip(flux, 0, None)
    detector_variance = ((source_shot_gain * source + background) / exposure_time_s
                         + (read_noise / exposure_time_s)**2)
    common_sigma = calib_floor * source
    observed = np.tile(flux if subtract_background else flux + background, (n_ccd, 1))
    ccd_gain = np.ones(n_ccd)
    if add_noise:
        rng = np.random.default_rng() if rng is None else rng
        expected_source = exposure_time_s * source / source_shot_gain
        if calib_floor > 0:
            ccd_gain = np.clip(1. + calib_floor * rng.standard_normal(n_ccd), 0., None)
            expected_source = expected_source[None, :] * ccd_gain[:, None]
        observed = source_shot_gain * rng.poisson(expected_source, size=observed.shape).astype(float)
        if np.any(background > 0):
            observed += rng.poisson(exposure_time_s * background, size=observed.shape)
        if read_noise > 0:
            observed += rng.normal(0., read_noise, size=observed.shape)
        observed /= exposure_time_s
        if subtract_background:
            observed -= background
    metadata = dict(noise_model=NOISE_MODEL if add_noise else "none",
                    noise_model_version=NOISE_MODEL_VERSION, add_noise=bool(add_noise),
                    ccd_exposure_time_s=float(exposure_time_s),
                    background_rate_e_per_s=background.copy(), read_noise_e=float(read_noise),
                    source_shot_gain=float(source_shot_gain), calib_floor=float(calib_floor),
                    ccd_source_flux_gain=ccd_gain,
                    expected_electrons_per_sample=exposure_time_s * (source + background),
                    sample_detector_sigma_flux=np.sqrt(detector_variance) if add_noise else np.zeros_like(flux),
                    sample_common_mode_sigma_flux=common_sigma if add_noise else np.zeros_like(flux),
                    sample_noise_sigma_flux=np.sqrt(detector_variance + common_sigma**2) if add_noise else np.zeros_like(flux),
                    poisson_source_flux_A_L=source, background_subtracted=bool(subtract_background),
                    n_negative_source_samples=int(np.sum(flux < 0)))
    return observed, metadata
