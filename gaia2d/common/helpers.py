"""Shared coordinates, catalogue utilities and photometry."""

import numpy as np
from astropy import (
    units as u,
)
from astropy.coordinates import (
    SkyCoord,
)
from scipy.ndimage import (
    map_coordinates,
)
GAIA_G_FLUX_ZP = 25.6874
N_AL = 18
AL_SAMPLE_ARCSEC = .059
AC_WINDOW_ARCSEC = 2.12
ARCSEC_PER_RAD = 180./np.pi*3600


def _column_array(sources, name):
    """Return a plain numpy array from an astropy Table or pandas DataFrame column."""
    return np.asarray(sources[name], dtype=float)


def _column_names(sources):
    return sources.colnames if hasattr(sources, "colnames") else sources.columns


def mag_to_flux_e_per_s(mag, zp=GAIA_G_FLUX_ZP):
    return 10 ** ((zp - np.asarray(mag, dtype=float)) / 2.5)




def _source_flux_e_per_s(sources):
    column_names = _column_names(sources)
    if "phot_g_mean_flux" in column_names:
        return _column_array(sources, "phot_g_mean_flux")
    if "phot_g_mean_mag" in column_names:
        return mag_to_flux_e_per_s(_column_array(sources, "phot_g_mean_mag"))
    raise ValueError("sources must include phot_g_mean_flux or phot_g_mean_mag")


def sky_sep(ra1, dec1, ra2, dec2):
    """Compute angular separation between two points on the sky in arcseconds."""
    c1 = SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg, frame="icrs")
    c2 = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg, frame="icrs")
    return c1.separation(c2).arcsecond


def _source_offsets_arcsec(sources, center):
    coords = SkyCoord(
        ra=_column_array(sources, "ra") * u.deg,
        dec=_column_array(sources, "dec") * u.deg,
        frame="icrs",
    )
    offsets = coords.transform_to(center.skyoffset_frame())
    return offsets.lon.to_value(u.arcsec), offsets.lat.to_value(u.arcsec)


def basis(ra_deg, dec_deg):
    ra,dec=np.deg2rad([ra_deg,dec_deg])
    return (np.array([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)]),
            np.array([-np.sin(ra),np.cos(ra),0.]),
            np.array([-np.sin(dec)*np.cos(ra),-np.sin(dec)*np.sin(ra),np.cos(dec)]))


def sky_vectors(coords, ra_deg, dec_deg):
    r,p,q=basis(ra_deg,dec_deg)
    e,n=np.meshgrid(coords,coords)
    v=r[:,None]+p[:,None]*e.ravel()/ARCSEC_PER_RAD+q[:,None]*n.ravel()/ARCSEC_PER_RAD
    return v/np.linalg.norm(v,axis=0)


def local_coordinates(vectors, ra_deg, dec_deg):
    r,p,q=basis(ra_deg,dec_deg)
    denominator=r@vectors
    return (p@vectors)/denominator*ARCSEC_PER_RAD,(q@vectors)/denominator*ARCSEC_PER_RAD


def source_index(sources, source_id):
    source_ids = np.asarray(sources["source_id"])
    matches = np.where(source_ids == source_id)[0]
    if len(matches) == 0:
        matches = np.where(source_ids.astype(str) == str(source_id))[0]
    if len(matches) == 0:
        raise ValueError(f"source_id {source_id} was not found")
    if len(matches) > 1:
        raise ValueError(f"source_id {source_id} appears multiple times")
    return matches[0]


def table_column_names(table):
    return table.colnames if hasattr(table, "colnames") else table.columns


def gaia_footprint_query(footprint):
    polygon_values = ",\n    ".join(f"{ra:.8f}, {dec:.8f}" for ra, dec in footprint)
    return f"""
SELECT source_id, ra, dec, parallax, parallax_error,
       pmra, pmra_error, pmdec, pmdec_error, ruwe,
       phot_g_mean_mag, phot_g_mean_flux, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp,
       radial_velocity, radial_velocity_error
FROM gaiadr3.gaia_source
WHERE 1=CONTAINS(
  POINT('ICRS', ra, dec),
  POLYGON('ICRS',
    {polygon_values})
)
""".strip()


def image_pixels_to_east_north(x_image, y_image, ref_ra, ref_dec, wcs, wcs_dx=0.0, wcs_dy=0.0):
    """Convert corrected image pixels to tangent-plane east/north offsets."""
    raw_x = np.asarray(x_image, dtype=float) - wcs_dx
    raw_y = np.asarray(y_image, dtype=float) - wcs_dy
    ra, dec = wcs.pixel_to_world_values(raw_x, raw_y)
    coords = SkyCoord(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg, frame="icrs")
    center = SkyCoord(ra=ref_ra * u.deg, dec=ref_dec * u.deg, frame="icrs")
    offsets = coords.transform_to(center.skyoffset_frame())
    return offsets.lon.to_value(u.arcsec), offsets.lat.to_value(u.arcsec)


def east_north_to_image_pixels(east_arcsec, north_arcsec, ref_ra, ref_dec, wcs, wcs_dx=0.0, wcs_dy=0.0):
    """Convert tangent-plane east/north offsets to corrected image pixels."""
    center = SkyCoord(ra=ref_ra * u.deg, dec=ref_dec * u.deg, frame="icrs")
    coords = SkyCoord(
        lon=np.asarray(east_arcsec) * u.arcsec,
        lat=np.asarray(north_arcsec) * u.arcsec,
        frame=center.skyoffset_frame(),
    ).transform_to("icrs")
    raw_x, raw_y = wcs.world_to_pixel_values(coords.ra.deg, coords.dec.deg)
    return raw_x + wcs_dx, raw_y + wcs_dy


def sample_image_at_source(
    sources,
    source_id,
    image,
    wcs,
    wcs_dx=0.0,
    wcs_dy=0.0,
    fov=1.0,
    n_side=40,
    clip_negative=True,
    fill_value=0.0,
):
    """Sample an image onto an east/north grid centered on a Gaia source."""
    idx = source_index(sources, source_id)
    ref = sources[idx]
    ref_ra = float(ref["ra"])
    ref_dec = float(ref["dec"])
    pixel_size = fov / n_side
    centers = np.linspace(-fov / 2, fov / 2, n_side, endpoint=False) + 0.5 * pixel_size
    east_grid, north_grid = np.meshgrid(centers, centers)
    x_sample, y_sample = east_north_to_image_pixels(
        east_grid,
        north_grid,
        ref_ra,
        ref_dec,
        wcs,
        wcs_dx=wcs_dx,
        wcs_dy=wcs_dy,
    )
    truth = map_coordinates(
        image,
        [y_sample, x_sample],
        order=1,
        mode="constant",
        cval=np.nan,
    )
    truth = np.nan_to_num(truth, nan=fill_value, posinf=fill_value, neginf=fill_value)
    if clip_negative:
        truth = np.clip(truth, 0, None)
    extent = [-fov / 2, fov / 2, -fov / 2, fov / 2]
    return truth, extent


def gaia_sources_in_fov(sources, source_id, fov, include_reference=False):
    """Return Gaia catalog sources in a local east/north square around source_id."""
    idx = source_index(sources, source_id)
    ref = sources[idx]
    ref_ra = float(ref["ra"])
    ref_dec = float(ref["dec"])

    coords = SkyCoord(
        ra=np.asarray(sources["ra"], dtype=float) * u.deg,
        dec=np.asarray(sources["dec"], dtype=float) * u.deg,
        frame="icrs",
    )
    center = SkyCoord(ra=ref_ra * u.deg, dec=ref_dec * u.deg, frame="icrs")
    offsets = coords.transform_to(center.skyoffset_frame())
    east_arcsec = offsets.lon.to_value(u.arcsec)
    north_arcsec = offsets.lat.to_value(u.arcsec)

    half_fov = 0.5 * fov
    in_fov = (
        np.isfinite(east_arcsec)
        & np.isfinite(north_arcsec)
        & (east_arcsec >= -half_fov)
        & (east_arcsec <= half_fov)
        & (north_arcsec >= -half_fov)
        & (north_arcsec <= half_fov)
    )
    if not include_reference:
        source_ids = np.asarray(sources["source_id"])
        is_reference = (source_ids == source_id) | (source_ids.astype(str) == str(source_id))
        in_fov &= ~is_reference

    neighbors = sources[in_fov].copy()
    neighbors["east_arcsec"] = east_arcsec[in_fov]
    neighbors["north_arcsec"] = north_arcsec[in_fov]
    return neighbors


def reconstruction_pixel_to_offsets(x_pixel, y_pixel, n_side, pixel_size):
    """Convert reconstruction image pixel coordinates to east/north arcsec."""
    east_arcsec = (np.asarray(x_pixel, dtype=float) - n_side / 2 + 0.5) * pixel_size
    north_arcsec = (np.asarray(y_pixel, dtype=float) - n_side / 2 + 0.5) * pixel_size
    return east_arcsec, north_arcsec


def photometer_reconstruction_sources(
    x_recon,
    n_side,
    pixel_size,
    *,
    fwhm_arcsec=0.075,
    threshold_sigma=5.0,
    aperture_radius_arcsec=None,
    annulus_inner_arcsec=None,
    annulus_outer_arcsec=None,
    exclude_border=True,
):
    """Detect sources in a reconstruction and measure aperture photometry.

    DAOStarFinder is used only for detection/centroids. Fluxes are measured
    with circular aperture photometry and a local annulus background estimate.
    This is not PSF fitting.
    """
    from astropy.stats import SigmaClip, sigma_clipped_stats
    from astropy.table import Table, hstack
    from photutils.aperture import (
        ApertureStats,
        CircularAnnulus,
        CircularAperture,
        aperture_photometry,
    )
    from photutils.detection import DAOStarFinder

    image = np.asarray(x_recon, dtype=float).reshape(n_side, n_side)
    image = np.where(np.isfinite(image), image, 0.0)
    detect_image = np.clip(image, 0, None)

    mean, median, std = sigma_clipped_stats(detect_image, sigma=3.0, maxiters=5)
    if not np.isfinite(std) or std <= 0:
        return Table()

    finder = DAOStarFinder(
        fwhm=fwhm_arcsec / pixel_size,
        threshold=threshold_sigma * std,
        exclude_border=exclude_border,
    )
    try:
        detections = finder(detect_image - median)
    except ValueError:
        return Table()
    if detections is None:
        return Table()
    detections = Table(detections)

    positions = np.transpose((detections["xcentroid"], detections["ycentroid"]))
    if aperture_radius_arcsec is None:
        aperture_radius_arcsec = max(1.5 * fwhm_arcsec, 2 * pixel_size)
    if annulus_inner_arcsec is None:
        annulus_inner_arcsec = 2.0 * aperture_radius_arcsec
    if annulus_outer_arcsec is None:
        annulus_outer_arcsec = 3.0 * aperture_radius_arcsec

    aperture = CircularAperture(positions, r=aperture_radius_arcsec / pixel_size)
    annulus = CircularAnnulus(
        positions,
        r_in=annulus_inner_arcsec / pixel_size,
        r_out=annulus_outer_arcsec / pixel_size,
    )
    phot = aperture_photometry(image, aperture)
    annulus_stats = ApertureStats(
        image,
        annulus,
        sigma_clip=SigmaClip(sigma=3.0, maxiters=5),
    )
    local_bkg = np.asarray(annulus_stats.median, dtype=float)
    aperture_sum = np.asarray(phot["aperture_sum"], dtype=float)
    aperture_area = float(aperture.area)
    net_flux = aperture_sum - local_bkg * aperture_area

    east_arcsec, north_arcsec = reconstruction_pixel_to_offsets(
        detections["xcentroid"],
        detections["ycentroid"],
        n_side,
        pixel_size,
    )
    detections["east_arcsec"] = east_arcsec
    detections["north_arcsec"] = north_arcsec
    detections["radius_arcsec"] = np.hypot(east_arcsec, north_arcsec)
    detections["aperture_sum"] = aperture_sum
    detections["local_bkg_per_pix"] = local_bkg
    detections["aperture_net_flux"] = net_flux
    detections["aperture_radius_arcsec"] = aperture_radius_arcsec
    detections["annulus_inner_arcsec"] = annulus_inner_arcsec
    detections["annulus_outer_arcsec"] = annulus_outer_arcsec
    detections["background_median"] = median
    detections["background_std"] = std
    detections["threshold_sigma"] = threshold_sigma
    detections["fwhm_arcsec"] = fwhm_arcsec
    return detections


def photometer_reconstruction_segments(
    x_recon,
    n_side,
    pixel_size,
    *,
    threshold_sigma=5.0,
    npixels=5,
):
    """Detect connected positive-flux islands and measure segment photometry.

    This is useful for elongated reconstruction artifacts because a connected
    elliptical source is treated as one segment instead of several DAOStarFinder
    point-source detections. The returned shape parameters are second-moment
    ellipse estimates, not PSF fits.
    """
    from astropy.stats import sigma_clipped_stats
    from astropy.table import Table
    from photutils.segmentation import SourceCatalog, detect_sources

    image = np.asarray(x_recon, dtype=float).reshape(n_side, n_side)
    image = np.where(np.isfinite(image), image, 0.0)
    detect_image = np.clip(image, 0, None)

    mean, median, std = sigma_clipped_stats(detect_image, sigma=3.0, maxiters=5)
    if not np.isfinite(std) or std <= 0:
        return Table()

    threshold = median + threshold_sigma * std
    segment_img = detect_sources(detect_image, threshold=threshold, npixels=npixels, connectivity=8)
    if segment_img is None:
        return Table()

    catalog = SourceCatalog(detect_image, segment_img, background=np.full_like(detect_image, median))
    segments = catalog.to_table()
    if len(segments) == 0:
        return Table()

    segments.rename_column("label", "id")
    east_arcsec, north_arcsec = reconstruction_pixel_to_offsets(
        segments["xcentroid"],
        segments["ycentroid"],
        n_side,
        pixel_size,
    )
    segments["east_arcsec"] = east_arcsec
    segments["north_arcsec"] = north_arcsec
    segments["radius_arcsec"] = np.hypot(east_arcsec, north_arcsec)
    segments["semimajor_sigma_arcsec"] = np.asarray(segments["semimajor_sigma"], dtype=float) * pixel_size
    segments["semiminor_sigma_arcsec"] = np.asarray(segments["semiminor_sigma"], dtype=float) * pixel_size
    orientation_deg = segments["orientation"].to_value(u.deg)
    segments["orientation_deg"] = orientation_deg
    segments["orientation_rad"] = np.deg2rad(orientation_deg)
    segments["aperture_net_flux"] = np.asarray(segments["segment_flux"], dtype=float)
    segments["background_median"] = median
    segments["background_std"] = std
    segments["threshold_sigma"] = threshold_sigma
    segments["npixels_threshold"] = npixels
    return segments


def match_photometry_tables(recon_phot, truth_phot, match_radius_arcsec=0.075):
    """One-to-one match reconstructed detections to truth detections in arcsec."""
    from astropy.table import Table
    from scipy.spatial import cKDTree

    n_recon = len(recon_phot)
    n_truth = len(truth_phot)
    if n_recon == 0 or n_truth == 0:
        return Table(
            names=[
                "recon_index",
                "truth_index",
                "match_distance_arcsec",
                "recon_flux",
                "truth_flux",
            ],
            dtype=[int, int, float, float, float],
        )

    recon_xy = np.column_stack([recon_phot["east_arcsec"], recon_phot["north_arcsec"]])
    truth_xy = np.column_stack([truth_phot["east_arcsec"], truth_phot["north_arcsec"]])
    tree = cKDTree(truth_xy)
    distances, truth_indices = tree.query(recon_xy, k=1, distance_upper_bound=match_radius_arcsec)

    candidate_rows = []
    for recon_index, (distance, truth_index) in enumerate(zip(distances, truth_indices)):
        if np.isfinite(distance) and truth_index < n_truth:
            candidate_rows.append((float(distance), int(recon_index), int(truth_index)))
    candidate_rows.sort()

    used_recon = set()
    used_truth = set()
    matched_rows = []
    for distance, recon_index, truth_index in candidate_rows:
        if recon_index in used_recon or truth_index in used_truth:
            continue
        used_recon.add(recon_index)
        used_truth.add(truth_index)
        matched_rows.append(
            (
                recon_index,
                truth_index,
                distance,
                float(recon_phot["aperture_net_flux"][recon_index]),
                float(truth_phot["aperture_net_flux"][truth_index]),
            )
        )

    names = [
        "recon_index",
        "truth_index",
        "match_distance_arcsec",
        "recon_flux",
        "truth_flux",
    ]
    if len(matched_rows) == 0:
        return Table(names=names, dtype=[int, int, float, float, float])
    return Table(rows=matched_rows, names=names)


def build_companion_recovery_table(
    sources,
    photometry_details,
    *,
    gaia_g_zeropoint=25.6874,
    primary_radius_arcsec=0.075,
    min_primary_flux=0.0,
    min_companion_flux=0.0,
    truth_phot_key="truth_phot",
):
    """Build a per-companion recovery table using reference-image truth fluxes.

    Truth-image fluxes are placed on an approximate Gaia G flux scale separately
    for each cutout by matching the central truth detection to the central Gaia
    source's ``phot_g_mean_flux``. Companion magnitudes are therefore local,
    Gaia-G-like estimates rather than formally calibrated image magnitudes.
    """
    from astropy.table import Table

    rows = []
    for source_id, details in photometry_details.items():
        source_id = int(source_id)
        idx = source_index(sources, source_id)
        primary_gaia_flux = float(sources[idx]["phot_g_mean_flux"])
        primary_gaia_mag = float(sources[idx]["phot_g_mean_mag"])
        truth_phot = details.get(truth_phot_key)
        if truth_phot is None:
            raise KeyError(
                f"photometry details for source {source_id} must include "
                f"'{truth_phot_key}'"
            )
        matches = details["matches"]

        if len(truth_phot) == 0 or not np.isfinite(primary_gaia_flux) or primary_gaia_flux <= 0:
            continue

        truth_radius = np.asarray(truth_phot["radius_arcsec"], dtype=float)
        primary_truth_index = int(np.nanargmin(truth_radius))
        primary_truth_radius = float(truth_radius[primary_truth_index])
        primary_truth_flux = float(truth_phot["aperture_net_flux"][primary_truth_index])
        if primary_truth_radius > primary_radius_arcsec:
            continue
        if not np.isfinite(primary_truth_flux) or primary_truth_flux <= min_primary_flux:
            continue

        truth_to_gaia_flux_scale = primary_gaia_flux / primary_truth_flux
        recovered_truth_indices = set(np.asarray(matches["truth_index"], dtype=int)) if len(matches) else set()

        for truth_index, truth_row in enumerate(truth_phot):
            if truth_index == primary_truth_index:
                continue

            companion_truth_flux = float(truth_row["aperture_net_flux"])
            if not np.isfinite(companion_truth_flux) or companion_truth_flux <= min_companion_flux:
                continue

            companion_gaia_flux = companion_truth_flux * truth_to_gaia_flux_scale
            if not np.isfinite(companion_gaia_flux) or companion_gaia_flux <= 0:
                continue

            companion_g_mag = -2.5 * np.log10(companion_gaia_flux) + gaia_g_zeropoint
            rows.append(
                (
                    source_id,
                    truth_index,
                    companion_truth_flux,
                    companion_gaia_flux,
                    companion_g_mag,
                    companion_g_mag - primary_gaia_mag,
                    float(truth_row["radius_arcsec"]),
                    float(truth_row["east_arcsec"]),
                    float(truth_row["north_arcsec"]),
                    truth_index in recovered_truth_indices,
                    primary_gaia_flux,
                    primary_gaia_mag,
                    primary_truth_flux,
                    truth_to_gaia_flux_scale,
                )
            )

    names = [
        "source_id",
        "truth_index",
        "truth_flux",
        "gaia_like_flux",
        "g_mag_est",
        "delta_g_est",
        "separation_arcsec",
        "east_arcsec",
        "north_arcsec",
        "recovered",
        "primary_gaia_flux",
        "primary_gaia_mag",
        "primary_truth_flux",
        "truth_to_gaia_flux_scale",
    ]
    dtype = [
        int,
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        bool,
        float,
        float,
        float,
        float,
    ]
    if len(rows) == 0:
        return Table(names=names, dtype=dtype)
    return Table(rows=rows, names=names, dtype=dtype)


def compare_reconstruction_to_image_photometry(
    sources,
    source_id,
    x_recon,
    image,
    wcs,
    wcs_dx,
    wcs_dy,
    n_side,
    pixel_size,
    *,
    fov=1.0,
    fwhm_arcsec=0.075,
    threshold_sigma=5.0,
    aperture_radius_arcsec=0.10,
    recon_detection_method="dao",
    truth_detection_method="dao",
    segment_npixels=5,
    match_radius_arcsec=0.075,
):
    """Photometer a reconstruction and reference image cutout, then compare detections."""
    from astropy.table import Table

    def run_photometry(values, detection_method):
        detection_method = detection_method.lower()
        if detection_method in {"dao", "daofinder", "point"}:
            return photometer_reconstruction_sources(
                values,
                n_side,
                pixel_size,
                fwhm_arcsec=fwhm_arcsec,
                threshold_sigma=threshold_sigma,
                aperture_radius_arcsec=aperture_radius_arcsec,
            )
        if detection_method in {"segment", "segments", "segmentation", "ellipse", "elliptical"}:
            return photometer_reconstruction_segments(
                values,
                n_side,
                pixel_size,
                threshold_sigma=threshold_sigma,
                npixels=segment_npixels,
            )
        raise ValueError(
            "detection_method must be one of 'dao', 'segments', or 'segmentation'"
        )

    truth_image, _ = sample_image_at_source(
        sources,
        source_id,
        image,
        wcs,
        wcs_dx=wcs_dx,
        wcs_dy=wcs_dy,
        fov=fov,
        n_side=n_side,
        clip_negative=True,
    )
    recon_phot = run_photometry(x_recon, recon_detection_method)
    truth_phot = run_photometry(truth_image.ravel(), truth_detection_method)
    matches = match_photometry_tables(
        recon_phot,
        truth_phot,
        match_radius_arcsec=match_radius_arcsec,
    )

    n_recon = len(recon_phot)
    n_truth = len(truth_phot)
    n_matched = len(matches)
    summary = Table(
        rows=[
            (
                int(source_id),
                n_recon,
                n_truth,
                n_matched,
                n_truth - n_matched,
                n_recon - n_matched,
                n_matched / n_truth if n_truth else np.nan,
                n_matched / n_recon if n_recon else np.nan,
            )
        ],
        names=[
            "source_id",
            "n_recon_detected",
            "n_truth_detected",
            "n_recovered",
            "n_missed",
            "n_hallucinated",
            "recovery_fraction",
            "purity",
        ],
    )
    return summary[0], recon_phot, truth_phot, matches, truth_image


import hashlib
from pathlib import Path

def file_hash(path, algorithm='sha256'):
    digest = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
