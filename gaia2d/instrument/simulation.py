
"""Gaia transit simulation of point-source and image scenes."""

import numpy as np
from astropy import (
    units as u,
)
from astropy.coordinates import (
    SkyCoord,
)
from gaia2d.common.helpers import (
    AC_WINDOW_ARCSEC,
    AL_SAMPLE_ARCSEC,
    GAIA_G_FLUX_ZP,
    N_AL,
    _source_offsets_arcsec,
    image_pixels_to_east_north,
    mag_to_flux_e_per_s,
    sky_sep,
    source_index,
    table_column_names,
)
from gaia2d.instrument.noise import (
    CCD_EXPOSURE_TIME_S,
    DEFAULT_BACKGROUND_PER_SAMPLE,
    DEFAULT_CALIB_FLOOR,
    DEFAULT_SOURCE_SHOT_GAIN,
    GAIA_AF_READ_NOISE_E,
    sample_ccd_flux,
)
from gaia2d.instrument.psf import (
    AC_PIXEL_ARCSEC,
    AL_PIXEL_ARCSEC,
    DEFAULT_MOFFAT_BETA,
    DEFAULT_PSF_MODEL,
    GAIA_FWHM_ARCSEC,
    GaiaLSFModel,
    LSF_TEMPLATE_VERSION,
    PSFConfig,
)
from gaia2d.recon.rl import (
    reconstruct_from_scans,
)

_QUAD_X, _QUAD_W = np.polynomial.legendre.leggauss(32)
_trapz = getattr(np, "trapezoid", None) or np.trapz




def simulate_gaia_transit_with_lsf(
    sources,
    reference_id,
    scan_angle,
    n_CCD=8,
    n_AL=18,
    delta_eta=0.059,
    AC_window=2.12,
    radius_arcsec=1.0,
    add_noise=True,
    rng=None,
    background=DEFAULT_BACKGROUND_PER_SAMPLE,
    read_noise=GAIA_AF_READ_NOISE_E,
    psf_model=DEFAULT_PSF_MODEL,
    gaia_fwhm_arcsec=GAIA_FWHM_ARCSEC,
    moffat_beta=DEFAULT_MOFFAT_BETA,
    exposure_time_s=CCD_EXPOSURE_TIME_S,
    gaia_model=None,
    source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN,
    calib_floor=DEFAULT_CALIB_FLOOR,
):
    """
    Simulate Gaia AL samples for one transit with a set of sources with known fluxes and assuming a LSF.

    For an isolated centered source, the noiseless flux in each CCD is
    normalized so that ``flux_A_L.sum()`` is approximately the source's
    ``phot_g_mean_flux`` in units of electrons per second. Summing across
    all CCDs gives approximately ``n_CCD * phot_g_mean_flux`` because the
    CCDs are repeated observations.

    With ``psf_model="gaia"`` (optionally a custom ``psf.GaiaLSFModel`` as
    ``gaia_model``) the PSF has unit integral over the whole plane and is not
    renormalized to the window: ``flux_A_L.sum()`` is ``phot_g_mean_flux``
    times the fraction of the PSF inside the window (~0.89 by default).
    """


    from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
    from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
    from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
    from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
    from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E
    from gaia2d.instrument.noise import sample_ccd_flux


    ref_source = sources[sources["source_id"] == reference_id][0]
    ref_ra, ref_dec = ref_source["ra"], ref_source["dec"]
    ra, dec = sources["ra"], sources["dec"]
    separations = sky_sep(ra, dec, ref_ra, ref_dec)
    nearby_sources = sources[separations < radius_arcsec]

    east_offset_arcsec, north_offset_arcsec = _source_offsets_arcsec(
        nearby_sources,
        center=SkyCoord(ref_ra * u.deg, ref_dec * u.deg, frame="icrs"),
    )
    eta_sources = east_offset_arcsec * np.sin(scan_angle) + north_offset_arcsec * np.cos(scan_angle)
    eta_perp = east_offset_arcsec * np.cos(scan_angle) - north_offset_arcsec * np.sin(scan_angle)
    in_ac = np.abs(eta_perp) < AC_window / 2

    eta_sources = eta_sources[in_ac]
    source_fluxes = nearby_sources[in_ac]["phot_g_mean_flux"]

    psf = PSFConfig(psf_model, moffat_beta, gaia=gaia_model)
    edges = (np.arange(n_AL + 1) - n_AL / 2) * delta_eta
    flux_A_L = np.zeros(n_AL)
    for eta_source, source_flux in zip(eta_sources, source_fluxes):
        weights = psf.sampled_lsf(edges - eta_source, gaia_fwhm_arcsec, AC_window)
        flux_A_L += source_flux * weights

    flux_A_L_CCD, _ = sample_ccd_flux(
        flux_A_L, n_ccd=n_CCD, exposure_time_s=exposure_time_s,
        background=background, read_noise=read_noise, add_noise=add_noise, rng=rng,
        source_shot_gain=source_shot_gain, calib_floor=calib_floor,
    )

    return flux_A_L_CCD


def simulate_gaia_transit_with_image(
    sources,
    reference_id,
    scan_angle,
    image,
    wcs,
    wcs_dx=0.0,
    wcs_dy=0.0,
    n_CCD=8,
    n_AL=18,
    delta_eta=0.059,
    AC_window=2.12,
    radius_arcsec=1.0,
    image_subsample=3,
    flux_scale=1.0,
    normalize_to_reference_flux=True,
    clip_negative=False,
    add_noise=True,
    rng=None,
    background=DEFAULT_BACKGROUND_PER_SAMPLE,
    read_noise=GAIA_AF_READ_NOISE_E,
    return_metadata=False,
    psf_model=DEFAULT_PSF_MODEL,
    gaia_fwhm_arcsec=GAIA_FWHM_ARCSEC,
    moffat_beta=DEFAULT_MOFFAT_BETA,
    exposure_time_s=CCD_EXPOSURE_TIME_S,
    source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN,
    calib_floor=DEFAULT_CALIB_FLOOR,
):
    """Simulate one Gaia transit by sampling an image scene.

    The image is sampled through the corrected WCS into the same local
    east/north tangent-plane coordinates used by the reconstruction matrix.
    When ``normalize_to_reference_flux`` is true, the raw image-derived AL
    profile is fit with a unit-flux Gaia LSF template plus a constant
    background. The full profile is then scaled so the fitted source amplitude
    recovers the Gaia ``phot_g_mean_flux`` for the reference source.
    Photon noise is drawn independently per CCD in electrons for
    ``exposure_time_s`` (default 4.42 s), then converted back to electrons/s.
    Optional background is in electrons/s per AL sample; optional read noise is
    in electrons per AL sample. Simulation defaults are 120 e-/s background
    per AL sample and 5 e- RMS read noise. Source variance gain defaults to 2
    and the independent per-CCD fractional source floor to 0.0033.
    """
    from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
    from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
    from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
    from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
    from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E
    from gaia2d.instrument.noise import sample_ccd_flux


    psf = PSFConfig(psf_model, moffat_beta)
    idx = source_index(sources, reference_id)
    ref = sources[idx]
    ref_ra = float(ref["ra"])
    ref_dec = float(ref["dec"])
    ref_x_raw, ref_y_raw = wcs.world_to_pixel_values(ref_ra, ref_dec)
    ref_x = float(ref_x_raw + wcs_dx)
    ref_y = float(ref_y_raw + wcs_dy)

    pixel_scale_arcsec = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0
    eta_size = n_AL * delta_eta
    half_diagonal_arcsec = 0.5 * np.hypot(eta_size, AC_window)
    half_box_arcsec = max(radius_arcsec, half_diagonal_arcsec) + 2 * pixel_scale_arcsec
    half_box_pix = half_box_arcsec / pixel_scale_arcsec

    x_min = max(0, int(np.floor(ref_x - half_box_pix)))
    x_max = min(image.shape[1], int(np.ceil(ref_x + half_box_pix)) + 1)
    y_min = max(0, int(np.floor(ref_y - half_box_pix)))
    y_max = min(image.shape[0], int(np.ceil(ref_y + half_box_pix)) + 1)
    if x_min >= x_max or y_min >= y_max:
        raise ValueError(f"source_id {reference_id} is outside the image")

    yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
    cutout = np.asarray(image[y_min:y_max, x_min:x_max], dtype=float)
    cutout = np.nan_to_num(cutout, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_negative:
        cutout = np.clip(cutout, 0, None)

    offsets = (np.arange(image_subsample, dtype=float) + 0.5) / image_subsample - 0.5
    sub_dx, sub_dy = np.meshgrid(offsets, offsets)
    sub_x = xx[..., None, None] + sub_dx
    sub_y = yy[..., None, None] + sub_dy
    sub_flux = cutout[..., None, None] / image_subsample**2

    east_arcsec, north_arcsec = image_pixels_to_east_north(
        sub_x,
        sub_y,
        ref_ra,
        ref_dec,
        wcs,
        wcs_dx=wcs_dx,
        wcs_dy=wcs_dy,
    )
    eta = east_arcsec * np.sin(scan_angle) + north_arcsec * np.cos(scan_angle)
    eta_perp = east_arcsec * np.cos(scan_angle) - north_arcsec * np.sin(scan_angle)

    eta_edges = (np.arange(n_AL + 1) - n_AL / 2) * delta_eta
    eta_centers = 0.5 * (eta_edges[:-1] + eta_edges[1:])
    sample_index = np.floor((eta - eta_edges[0]) / delta_eta).astype(int)
    in_sample = (
        (sample_index >= 0)
        & (sample_index < n_AL)
        & (np.abs(eta_perp) <= AC_window / 2)
    )

    sub_flux_full = np.broadcast_to(sub_flux, eta.shape)
    flux_A_L = np.zeros(n_AL, dtype=float)
    np.add.at(flux_A_L, sample_index[in_sample], (sub_flux_full * flux_scale)[in_sample])
    raw_flux_A_L = flux_A_L.copy()

    lsf_fit_amplitude = np.nan
    lsf_fit_background = np.nan
    lsf_flux_scale = 1.0
    unit_lsf = np.full(n_AL, np.nan, dtype=float)
    column_names = table_column_names(sources)
    if normalize_to_reference_flux:
        if "phot_g_mean_flux" not in column_names:
            raise ValueError("normalize_to_reference_flux=True requires phot_g_mean_flux")

        unit_lsf = psf.sampled_lsf(eta_edges, gaia_fwhm_arcsec, AC_window)

        finite = np.isfinite(flux_A_L)
        if np.count_nonzero(finite) < 2:
            raise ValueError("not enough finite AL samples to fit Gaia LSF amplitude")
        design = np.column_stack([unit_lsf[finite], np.ones(np.count_nonzero(finite))])
        lsf_fit_amplitude, lsf_fit_background = np.linalg.lstsq(
            design,
            flux_A_L[finite],
            rcond=None,
        )[0]
        if lsf_fit_amplitude <= 0:
            raise ValueError(f"non-positive fitted Gaia LSF amplitude: {lsf_fit_amplitude}")
        lsf_flux_scale = float(ref["phot_g_mean_flux"]) / lsf_fit_amplitude
        flux_A_L *= lsf_flux_scale
    normalized_flux_A_L = flux_A_L.copy()

    flux_A_L_CCD, noise_metadata = sample_ccd_flux(
        flux_A_L, n_ccd=n_CCD, exposure_time_s=exposure_time_s,
        background=background, read_noise=read_noise, add_noise=add_noise, rng=rng,
        source_shot_gain=source_shot_gain, calib_floor=calib_floor,
    )

    metadata = {
        "reference_id": int(reference_id),
        "ref_ra": ref_ra,
        "ref_dec": ref_dec,
        "ref_x": ref_x,
        "ref_y": ref_y,
        "pixel_scale_arcsec": pixel_scale_arcsec,
        "eta_edges": eta_edges,
        "eta_centers": eta_centers,
        "cutout_bounds": (x_min, x_max, y_min, y_max),
        "scan_angle": scan_angle,
        "AC_window": AC_window,
        "psf_model": psf.model,
        "moffat_beta": psf.beta,
        "gaia_fwhm_arcsec": gaia_fwhm_arcsec,
        "lsf_template_version": LSF_TEMPLATE_VERSION,
        "raw_lsf_fit_amplitude": lsf_fit_amplitude,
        "raw_lsf_fit_background": lsf_fit_background,
        "raw_flux_A_L": raw_flux_A_L,
        "normalized_flux_A_L": normalized_flux_A_L,
        "unit_lsf": unit_lsf,
        "input_flux_scale": flux_scale,
        "lsf_flux_scale": lsf_flux_scale,
        "scaled_lsf_fit_amplitude": lsf_fit_amplitude * lsf_flux_scale,
        **noise_metadata,
        "reference_phot_g_mean_flux": (
            float(ref["phot_g_mean_flux"]) if "phot_g_mean_flux" in column_names else np.nan
        ),
        "source_flux_per_ccd": np.sum(flux_A_L),
        "mean_flux_per_ccd": flux_A_L_CCD,
    }
    if return_metadata:
        return flux_A_L_CCD, metadata
    return flux_A_L_CCD


def prepare_image_transit_scene(
    sources,
    reference_id,
    image,
    wcs,
    wcs_dx=0.0,
    wcs_dy=0.0,
    n_AL=18,
    delta_eta=0.059,
    AC_window=2.12,
    radius_arcsec=1.0,
    image_subsample=3,
    flux_scale=1.0,
    clip_negative=False,
    psf_model=DEFAULT_PSF_MODEL,
    gaia_fwhm_arcsec=GAIA_FWHM_ARCSEC,
    moffat_beta=DEFAULT_MOFFAT_BETA,
):
    """Precompute image samples for repeated scan-angle projections of one source."""


    psf = PSFConfig(psf_model, moffat_beta)
    idx = source_index(sources, reference_id)
    ref = sources[idx]
    ref_ra = float(ref["ra"])
    ref_dec = float(ref["dec"])
    ref_x_raw, ref_y_raw = wcs.world_to_pixel_values(ref_ra, ref_dec)
    ref_x = float(ref_x_raw + wcs_dx)
    ref_y = float(ref_y_raw + wcs_dy)

    pixel_scale_arcsec = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0
    eta_size = n_AL * delta_eta
    half_diagonal_arcsec = 0.5 * np.hypot(eta_size, AC_window)
    half_box_arcsec = max(radius_arcsec, half_diagonal_arcsec) + 2 * pixel_scale_arcsec
    half_box_pix = half_box_arcsec / pixel_scale_arcsec

    x_min = max(0, int(np.floor(ref_x - half_box_pix)))
    x_max = min(image.shape[1], int(np.ceil(ref_x + half_box_pix)) + 1)
    y_min = max(0, int(np.floor(ref_y - half_box_pix)))
    y_max = min(image.shape[0], int(np.ceil(ref_y + half_box_pix)) + 1)
    if x_min >= x_max or y_min >= y_max:
        raise ValueError(f"source_id {reference_id} is outside the image")

    yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
    cutout = np.asarray(image[y_min:y_max, x_min:x_max], dtype=float)
    cutout = np.nan_to_num(cutout, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_negative:
        cutout = np.clip(cutout, 0, None)

    offsets = (np.arange(image_subsample, dtype=float) + 0.5) / image_subsample - 0.5
    sub_dx, sub_dy = np.meshgrid(offsets, offsets)
    sub_x = xx[..., None, None] + sub_dx
    sub_y = yy[..., None, None] + sub_dy
    sub_flux = (cutout[..., None, None] / image_subsample**2) * flux_scale

    east_arcsec, north_arcsec = image_pixels_to_east_north(
        sub_x,
        sub_y,
        ref_ra,
        ref_dec,
        wcs,
        wcs_dx=wcs_dx,
        wcs_dy=wcs_dy,
    )

    eta_edges = (np.arange(n_AL + 1) - n_AL / 2) * delta_eta
    eta_centers = 0.5 * (eta_edges[:-1] + eta_edges[1:])
    column_names = table_column_names(sources)

    return {
        "psf_model": psf.model,
        "moffat_beta": psf.beta,
        "gaia_fwhm_arcsec": gaia_fwhm_arcsec,
        "reference_id": int(reference_id),
        "ref": ref,
        "ref_ra": ref_ra,
        "ref_dec": ref_dec,
        "ref_x": ref_x,
        "ref_y": ref_y,
        "pixel_scale_arcsec": pixel_scale_arcsec,
        "cutout_bounds": (x_min, x_max, y_min, y_max),
        "east_arcsec": np.asarray(east_arcsec, dtype=float),
        "north_arcsec": np.asarray(north_arcsec, dtype=float),
        "sub_flux": np.asarray(sub_flux, dtype=float),
        "eta_edges": eta_edges,
        "eta_centers": eta_centers,
        "n_AL": n_AL,
        "delta_eta": delta_eta,
        "AC_window": AC_window,
        "column_names": column_names,
    }


def simulate_gaia_transit_from_prepared_scene(
    scene,
    scan_angle,
    n_CCD=8,
    normalize_to_reference_flux=True,
    add_noise=True,
    rng=None,
    read_noise=GAIA_AF_READ_NOISE_E,
    return_metadata=False,
    background=DEFAULT_BACKGROUND_PER_SAMPLE,
    exposure_time_s=CCD_EXPOSURE_TIME_S,
    source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN,
    calib_floor=DEFAULT_CALIB_FLOOR,
):
    """Simulate one Gaia transit from a precomputed image-transit scene."""
    from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
    from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
    from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
    from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
    from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E
    from gaia2d.instrument.noise import sample_ccd_flux


    psf = PSFConfig(scene["psf_model"], scene["moffat_beta"])
    gaia_fwhm_arcsec = scene["gaia_fwhm_arcsec"]
    eta = scene["east_arcsec"] * np.sin(scan_angle) + scene["north_arcsec"] * np.cos(scan_angle)
    eta_perp = scene["east_arcsec"] * np.cos(scan_angle) - scene["north_arcsec"] * np.sin(scan_angle)
    eta_edges = scene["eta_edges"]
    eta_centers = scene["eta_centers"]
    n_AL = scene["n_AL"]
    delta_eta = scene["delta_eta"]
    AC_window = scene["AC_window"]

    sample_index = np.floor((eta - eta_edges[0]) / delta_eta).astype(int)
    in_sample = (
        (sample_index >= 0)
        & (sample_index < n_AL)
        & (np.abs(eta_perp) <= AC_window / 2)
    )

    sub_flux_full = np.broadcast_to(scene["sub_flux"], eta.shape)
    flux_A_L = np.zeros(n_AL, dtype=float)
    np.add.at(flux_A_L, sample_index[in_sample], sub_flux_full[in_sample])
    raw_flux_A_L = flux_A_L.copy()

    lsf_fit_amplitude = np.nan
    lsf_fit_background = np.nan
    lsf_flux_scale = 1.0
    unit_lsf = np.full(n_AL, np.nan, dtype=float)
    if normalize_to_reference_flux:
        if "phot_g_mean_flux" not in scene["column_names"]:
            raise ValueError("normalize_to_reference_flux=True requires phot_g_mean_flux")
        unit_lsf = psf.sampled_lsf(eta_edges, gaia_fwhm_arcsec, AC_window)

        finite = np.isfinite(flux_A_L)
        if np.count_nonzero(finite) < 2:
            raise ValueError("not enough finite AL samples to fit Gaia LSF amplitude")
        design = np.column_stack([unit_lsf[finite], np.ones(np.count_nonzero(finite))])
        lsf_fit_amplitude, lsf_fit_background = np.linalg.lstsq(
            design,
            flux_A_L[finite],
            rcond=None,
        )[0]
        if lsf_fit_amplitude <= 0:
            raise ValueError(f"non-positive fitted Gaia LSF amplitude: {lsf_fit_amplitude}")
        lsf_flux_scale = float(scene["ref"]["phot_g_mean_flux"]) / lsf_fit_amplitude
        flux_A_L *= lsf_flux_scale
    normalized_flux_A_L = flux_A_L.copy()

    flux_A_L_CCD, noise_metadata = sample_ccd_flux(
        flux_A_L, n_ccd=n_CCD, exposure_time_s=exposure_time_s,
        background=background, read_noise=read_noise, add_noise=add_noise, rng=rng,
        source_shot_gain=source_shot_gain, calib_floor=calib_floor,
    )

    metadata = {
        "reference_id": scene["reference_id"],
        "ref_ra": scene["ref_ra"],
        "ref_dec": scene["ref_dec"],
        "ref_x": scene["ref_x"],
        "ref_y": scene["ref_y"],
        "pixel_scale_arcsec": scene["pixel_scale_arcsec"],
        "eta_edges": eta_edges,
        "eta_centers": eta_centers,
        "cutout_bounds": scene["cutout_bounds"],
        "scan_angle": scan_angle,
        "AC_window": AC_window,
        "psf_model": psf.model,
        "moffat_beta": psf.beta,
        "gaia_fwhm_arcsec": gaia_fwhm_arcsec,
        "lsf_template_version": LSF_TEMPLATE_VERSION,
        "raw_lsf_fit_amplitude": lsf_fit_amplitude,
        "raw_lsf_fit_background": lsf_fit_background,
        "raw_flux_A_L": raw_flux_A_L,
        "normalized_flux_A_L": normalized_flux_A_L,
        "unit_lsf": unit_lsf,
        "input_flux_scale": 1.0,
        "lsf_flux_scale": lsf_flux_scale,
        "scaled_lsf_fit_amplitude": lsf_fit_amplitude * lsf_flux_scale,
        **noise_metadata,
        "reference_phot_g_mean_flux": (
            float(scene["ref"]["phot_g_mean_flux"]) if "phot_g_mean_flux" in scene["column_names"] else np.nan
        ),
        "source_flux_per_ccd": np.sum(flux_A_L),
        "mean_flux_per_ccd": flux_A_L_CCD,
    }
    if return_metadata:
        return flux_A_L_CCD, metadata
    return flux_A_L_CCD


def g_mag_to_flux(g_mag, zp=GAIA_G_FLUX_ZP):
    """Gaia G magnitude -> G-band flux in e-/s (same zero point as gaia2d)."""

    return mag_to_flux_e_per_s(g_mag, zp)


def al_sample_edges(n_al=N_AL, delta_eta=AL_SAMPLE_ARCSEC):
    """AL sample edges in arcsec, centred on the window centre."""


    return (np.arange(n_al + 1) - n_al / 2) * delta_eta


def continuous_al_lsf(eta, ac_offset=0., al_offset=0., *, psf_model=DEFAULT_PSF_MODEL,
                      moffat_beta=DEFAULT_MOFFAT_BETA, fwhm_arcsec=GAIA_FWHM_ARCSEC,
                      ac_window_arcsec=AC_WINDOW_ARCSEC, gaia_model=None):
    """Fraction of the source flux per arcsec of AL, at window coordinate ``eta``.

    ``ac_offset`` is the AC distance between the window centre and the source;
    ``al_offset`` is the source's AL position in window coordinates.
    ``psf_model="gaia"`` uses ``gaia_model`` (default ``GaiaLSFModel()``);
    ``fwhm_arcsec`` and ``moffat_beta`` are then ignored. The profile is not
    pixel-integrated: sampling integrates it over each AL sample.
    """


    psf = PSFConfig(psf_model, moffat_beta, gaia=gaia_model)
    return psf.lsf(np.asarray(eta, float) - al_offset, fwhm_arcsec,
                   ac_window_arcsec, ac_center_arcsec=ac_offset)


def sampled_al_lsf(ac_offset=0., al_offset=0., edges=None, **psf_kwargs):
    """Fraction of the total source flux falling in each AL sample (not renormalized)."""
    edges = al_sample_edges() if edges is None else np.asarray(edges, float)
    centers, half = .5 * (edges[:-1] + edges[1:]), .5 * np.diff(edges)
    eta = centers[:, None] + half[:, None] * _QUAD_X
    return half * (continuous_al_lsf(eta, ac_offset, al_offset, **psf_kwargs) @ _QUAD_W)


def ac_window_fraction(ac_offset, **psf_kwargs):
    """Fraction of the source flux inside the AC window, summed over all AL."""


    if str(psf_kwargs.get("psf_model", DEFAULT_PSF_MODEL)).lower() == "gaia":
        model = psf_kwargs.get("gaia_model") or GaiaLSFModel()
        frac = model.ac_window_fraction(ac_offset, psf_kwargs.get("ac_window_arcsec") or AC_WINDOW_ARCSEC)
        return frac if np.ndim(ac_offset) else float(frac)
    eta = np.linspace(-3., 3., 6001)
    offsets = np.atleast_1d(np.asarray(ac_offset, float))
    frac = np.array([_trapz(continuous_al_lsf(eta, d, **psf_kwargs), eta) for d in offsets])
    return frac if np.ndim(ac_offset) else frac[0]


def measured_al_profile(g_mag, ac_offset=0., al_offset=0., *, edges=None, add_noise=False,
                        n_ccd=1, exposure_time_s=CCD_EXPOSURE_TIME_S, rng=None,
                        source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN, calib_floor=DEFAULT_CALIB_FLOOR,
                        background=0., read_noise=0., **psf_kwargs):
    """AL samples (e-/s) for one source of magnitude ``g_mag``.

    Returns ``(eta_centers, profile)``. Noiseless: profile has shape (n_al,).
    With ``add_noise``: shape (n_ccd, n_al), sampled per CCD via the shared ``noise`` model.
    """
    from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
    from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
    from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
    from gaia2d.instrument.noise import sample_ccd_flux
    edges = al_sample_edges() if edges is None else np.asarray(edges, float)
    flux = g_mag_to_flux(g_mag) * sampled_al_lsf(ac_offset, al_offset, edges, **psf_kwargs)
    if add_noise:
        flux, _ = sample_ccd_flux(flux, n_ccd=n_ccd, exposure_time_s=exposure_time_s, rng=rng,
                                  source_shot_gain=source_shot_gain, calib_floor=calib_floor,
                                  background=background, read_noise=read_noise)
    return .5 * (edges[:-1] + edges[1:]), flux






def make_sources(g_mag, companions=(), *, source_id=1, ra=150., dec=2., phot_g_mean_flux=None):
    """Central source plus companions, as an astropy Table.

    ``companions``: iterable of ``(east_arcsec, north_arcsec, flux_ratio)``
    relative to the central source; each gets ``source_id + i`` and
    ``phot_g_mean_flux = flux_ratio * central flux`` (G from the same zero point).
    """

    from astropy.table import Table
    flux0 = g_mag_to_flux(g_mag) if phot_g_mean_flux is None else float(phot_g_mean_flux)
    rows = [(source_id, ra, dec, flux0)]
    for i, (east, north, ratio) in enumerate(companions, start=1):
        rows.append((source_id + i, ra + east / 3600 / np.cos(np.radians(dec)),
                     dec + north / 3600, ratio * flux0))
    ids, ras, decs, fluxes = map(np.array, zip(*rows))
    return Table(dict(source_id=ids, ra=ras, dec=decs,
                      phot_g_mean_mag=GAIA_G_FLUX_ZP - 2.5 * np.log10(fluxes),
                      phot_g_mean_flux=fluxes))


def simulate_scans(sources, source_id, scan_angles, *, n_ccd=8, add_noise=True, rng=None,
                   psf_model="gaia", gaia_model=None, **transit_kwargs):
    """AL samples for each scan: shape (n_scans, n_ccd, n_al), e-/s per sample.

    Each transit's window is centred on the source and every CCD integrates the
    AL LSF over its samples (``gaia2d.simulate_gaia_transit_with_lsf``),
    with the shared source-gain/fractional-floor noise model per CCD.
    """

    return np.asarray([simulate_gaia_transit_with_lsf(
        sources, source_id, psi, n_CCD=n_ccd, add_noise=add_noise, rng=rng,
        psf_model=psf_model, gaia_model=gaia_model, **transit_kwargs) for psi in scan_angles])


def get_gost_one_position(*, ra, dec, data_release="dr4"):
    """GOST scan metadata from the optional gaiamock package.

    gaiamock is not a dependency: clone it (with its scan cache) and either put
    it on PYTHONPATH or set GAIAMOCK_DIR to the checkout.
    """
    import os
    import sys
    directory = os.environ.get('GAIAMOCK_DIR')
    if directory and directory not in sys.path:
        sys.path.insert(0, directory)
    try:
        import gaiamock
    except ImportError as exc:
        raise RuntimeError('Gaia scan angles need the optional gaiamock checkout: set GAIAMOCK_DIR '
                           'to its path. Reconstructing real epoch images does not need it.') from exc
    return gaiamock.get_gost_one_position(ra=float(ra),dec=float(dec),data_release=data_release)


def gaia_scan_angles(ra, dec, data_release="dr4"):
    """Gaia scan angles [rad] from the separately installed gaiamock GOST cache."""
    scans=get_gost_one_position(ra=ra,dec=dec,data_release=data_release)
    return np.asarray(scans["scanAngle[rad]"],float)


def scene_from_vis_components(gaia_row, component_ra, component_dec, component_flux, *,
                              gaia_catalog=None, match_radius_arcsec=0.15, search_radius_arcsec=1.5):
    """Sources table for scan simulation from VIS PSF-photometry components.

    Row 0 is the Gaia source itself with zero flux: it only fixes where the
    windows are centred (``simulate_gaia_transit_with_lsf`` reference). The
    components share the Gaia ``phot_g_mean_flux`` in proportion to their VIS
    PSF fluxes, f_i = F * q_i / sum(q), i.e. sum(f_i) = F with VIS flux ratios.

    If ``gaia_catalog`` is given, a component within ``match_radius_arcsec`` of a
    *different* Gaia source is treated as resolved by Gaia: it takes that
    source's own phot_g_mean_flux and is left out of the split.
    """

    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    import astropy.units as u
    ra, dec = np.atleast_1d(component_ra).astype(float), np.atleast_1d(component_dec).astype(float)
    q = np.atleast_1d(component_flux).astype(float)
    total = float(gaia_row["phot_g_mean_flux"])
    flux = np.full(len(q), np.nan)
    gaia_match = np.full(len(q), -1, dtype=np.int64)
    if gaia_catalog is not None:
        ref = SkyCoord(float(gaia_row["ra"]) * u.deg, float(gaia_row["dec"]) * u.deg)
        cat = SkyCoord(np.asarray(gaia_catalog["ra"], float) * u.deg, np.asarray(gaia_catalog["dec"], float) * u.deg)
        near = (ref.separation(cat).arcsec < search_radius_arcsec) & \
               (np.asarray(gaia_catalog["source_id"]) != gaia_row["source_id"])
        if np.any(near):
            others = gaia_catalog[near]
            comps = SkyCoord(ra * u.deg, dec * u.deg)
            idx, sep, _ = comps.match_to_catalog_sky(SkyCoord(np.asarray(others["ra"], float) * u.deg,
                                                               np.asarray(others["dec"], float) * u.deg))
            for i, (j, s) in enumerate(zip(idx, sep.arcsec)):
                if s < match_radius_arcsec and np.isfinite(others["phot_g_mean_flux"][j]):
                    flux[i] = float(others["phot_g_mean_flux"][j])
                    gaia_match[i] = int(others["source_id"][j])
    shared = ~np.isfinite(flux)
    flux[shared] = total * q[shared] / q[shared].sum()
    ids = int(gaia_row["source_id"]) * 0 + np.arange(len(q) + 1) + 1   # 1 = reference, 2.. = components
    return Table(dict(source_id=ids,
                      ra=np.r_[float(gaia_row["ra"]), ra], dec=np.r_[float(gaia_row["dec"]), dec],
                      phot_g_mean_flux=np.r_[0., flux],
                      phot_g_mean_mag=np.r_[np.nan, GAIA_G_FLUX_ZP - 2.5 * np.log10(flux)],
                      gaia_resolved_id=np.r_[-1, gaia_match]))


def simulate_offset_scans(east, north, flux, scan_angles, *, n_ccd=8, n_al=N_AL,
                          delta_eta=AL_SAMPLE_ARCSEC, ac_window_arcsec=AC_WINDOW_ARCSEC,
                          add_noise=True, rng=None, gaia_model=None,
                          exposure_time_s=CCD_EXPOSURE_TIME_S, background=DEFAULT_BACKGROUND_PER_SAMPLE, read_noise=GAIA_AF_READ_NOISE_E,
                          subtract_background=True, source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN,
                          calib_floor=DEFAULT_CALIB_FLOOR):
    """AL samples (n_scans, n_ccd, n_al) in e-/s for point sources at (east, north)
    arcsec offsets with total fluxes ``flux`` (e-/s), windows centred on (0, 0).

    Each source's PSF is integrated over every AL sample and over the AC window
    *at that source's AC offset* (so a source near or beyond the window edge
    contributes only the part of its PSF inside the window), then the CCDs are
    sampled with ``noise.sample_ccd_flux``. Uses the physical Gaia PSF
    (``gaia_model``, default ``GaiaLSFModel()``).
    """


    from gaia2d.instrument.noise import CCD_EXPOSURE_TIME_S
    from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
    from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
    from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
    from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E
    from gaia2d.instrument.noise import sample_ccd_flux

    model = GaiaLSFModel() if gaia_model is None else gaia_model
    east, north, flux = (np.atleast_1d(np.asarray(a, float)) for a in (east, north, flux))
    edges = al_sample_edges(n_al, delta_eta)
    out = np.empty((len(scan_angles), n_ccd, n_al))
    for s, psi in enumerate(np.asarray(scan_angles, float)):
        eta = east * np.sin(psi) + north * np.cos(psi)
        ac = east * np.cos(psi) - north * np.sin(psi)
        profile = np.zeros(n_al)
        for e, a, f in zip(eta, ac, flux):
            profile += f * sampled_al_lsf(a, e, edges, psf_model="gaia", gaia_model=model,
                                          ac_window_arcsec=ac_window_arcsec)
        out[s], _ = sample_ccd_flux(profile, n_ccd=n_ccd, exposure_time_s=exposure_time_s,
                                    background=background, read_noise=read_noise,
                                    add_noise=add_noise, rng=rng,
                                    subtract_background=subtract_background,
                                    source_shot_gain=source_shot_gain, calib_floor=calib_floor)
    return out


def binary_grid(separations, delta_g, g_primary, *, scan_angles, fov=1.0, pixel_size=0.025,
                gaia_model=None, rng=None, background=DEFAULT_BACKGROUND_PER_SAMPLE, read_noise=GAIA_AF_READ_NOISE_E,
                source_shot_gain=DEFAULT_SOURCE_SHOT_GAIN, calib_floor=DEFAULT_CALIB_FLOOR,
                **recon_kwargs):
    """Reconstruct a grid of binaries on the north = 0 line, centred on the
    window: primary at (-sep/2, 0), companion at (+sep/2, 0) with
    G = g_primary + delta_g, so both lie inside the 1" field.

    ``background`` (e-/s per AL sample) and ``read_noise`` (e- per sample) go to
    ``noise.sample_ccd_flux``. Returns a dict keyed by (sep, delta_g) with the
    scans, reconstruction and the input fluxes.
    """
    from gaia2d.instrument.noise import DEFAULT_BACKGROUND_PER_SAMPLE
    from gaia2d.instrument.noise import DEFAULT_CALIB_FLOOR
    from gaia2d.instrument.noise import DEFAULT_SOURCE_SHOT_GAIN
    from gaia2d.instrument.noise import GAIA_AF_READ_NOISE_E

    rng = np.random.default_rng() if rng is None else rng
    f1 = float(g_mag_to_flux(g_primary))
    results = {}
    for dg in delta_g:
        f2 = f1 * 10 ** (-0.4 * dg)
        for sep in separations:
            scans = simulate_offset_scans([-sep / 2, sep / 2], [0., 0.], [f1, f2], scan_angles,
                                          rng=rng, gaia_model=gaia_model,
                                          background=background, read_noise=read_noise,
                                          source_shot_gain=source_shot_gain, calib_floor=calib_floor)
            recon = reconstruct_from_scans(scans, scan_angles, fov=fov, pixel_size=pixel_size,
                                           **recon_kwargs)
            results[sep, dg] = dict(scans=scans, recon=recon, flux=(f1, f2))
    return results
