"""Shared figure style, scan diagnostics and reconstruction plots."""

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import (
    Table,
)
from astropy.visualization import (
    AsinhStretch,
    ImageNormalize,
    LogStretch,
    PercentileInterval,
)
from gaia2d.common.helpers import (
    AC_WINDOW_ARCSEC,
    AL_SAMPLE_ARCSEC,
    _column_array,
    _column_names,
    _source_flux_e_per_s,
    gaia_sources_in_fov,
    sample_image_at_source,
    source_index,
)
from pathlib import (
    Path,
)
from gaia2d.instrument.psf import (
    AC_PIXEL_ARCSEC,
    AL_PIXEL_ARCSEC,
    DEFAULT_MOFFAT_BETA,
    DEFAULT_PSF_MODEL,
    GAIA_FWHM_ARCSEC,
    PSFConfig,
)
from gaia2d.instrument.simulation import (
    ac_window_fraction,
    al_sample_edges,
    continuous_al_lsf,
    g_mag_to_flux,
    sampled_al_lsf,
)


def plot_reconstructed_image(
    x,
    n_side,
    pixel_size=None,
    scan_angles=None,
    extent=None,
    ax=None,
    cmap="inferno",
    log_norm=True,
    scan_line_alpha=0.25,
    scan_line_width=0.6,
):
    from matplotlib.colors import LogNorm

    x_recon = x.reshape(n_side, n_side)
    positive = x_recon[np.isfinite(x_recon) & (x_recon > 0)]
    if positive.size == 0:
        raise ValueError("x must contain at least one positive finite value for log normalization")

    if extent is None:
        if pixel_size is None:
            half_size = 0.5
        else:
            half_size = 0.5 * n_side * pixel_size
        extent = [-half_size, half_size, -half_size, half_size]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    vmin = np.nanpercentile(positive, 1)
    vmax = np.nanpercentile(positive, 99.8)
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = positive.max()
    if vmax <= vmin:
        vmax = vmin + 1
    norm = None
    if log_norm:
        vmin = max(vmin, np.nextafter(0, 1))
        norm = LogNorm(vmin=vmin, vmax=vmax)

    image = ax.imshow(
        x_recon,
        origin="lower",
        extent=extent,
        cmap=cmap,
        norm=norm,
        vmin=None if log_norm else vmin,
        vmax=None if log_norm else vmax,
    )
    ax.set_xlabel(r"$\rm east\ offset\ [arcsec]$")
    ax.set_ylabel(r"$\rm north\ offset\ [arcsec]$")
    fig.colorbar(image, ax=ax, label=r"$\rm flux\ [e^-\,s^{-1}\,pixel^{-1}]$")

    if scan_angles is not None:
        scan_angles = np.asarray(scan_angles, dtype=float)
        x_min, x_max, y_min, y_max = extent
        radius = np.hypot(x_max - x_min, y_max - y_min)
        for psi in scan_angles:
            direction_x = np.sin(psi)
            direction_y = np.cos(psi)
            ax.plot(
                [-radius * direction_x, radius * direction_x],
                [-radius * direction_y, radius * direction_y],
                color="white",
                alpha=scan_line_alpha,
                lw=scan_line_width,
            )

    ax.set_title(r"$\rm reconstructed\ image$")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    return fig, ax


def plot_scan_reconstructions(images, scan_angle_sets, titles, *, fov=1.0, stretch="asinh",
                              cmap="gray_r", max_scan_lines=None, truth_offsets=((0., 0.),),
                              savepath=None):
    """Reconstructions side by side (east/north offsets), scan directions overlaid.
    ``truth_offsets``: (east, north) arcsec of the true sources, marked with +."""

    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharex=True, sharey=True,
                             constrained_layout=True)
    extent = (-fov / 2, fov / 2, -fov / 2, fov / 2)
    for ax, image, angles, title in zip(np.atleast_1d(axes), images, scan_angle_sets, titles):
        im = ax.imshow(image, origin="lower", extent=extent, cmap=cmap,
                       norm=display_norm(image, stretch=stretch))
        draw_scan_geometry(ax, angles, fov, color="cyan", alpha=.2, lw=.6, max_scans=max_scan_lines)
        for east, north in truth_offsets:
            ax.plot(east, north, "+", color="magenta", ms=8, mew=1.2)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_title(title, fontsize=15)
        ax.set_xlabel(r"$\rm east\ offset\ [arcsec]$", fontsize=15)
        fig.colorbar(im, ax=ax, shrink=0.61, label=r"$\rm flux\ [e^-\,s^{-1}\,pixel^{-1}]$")
    np.atleast_1d(axes)[0].set_ylabel(r"$\rm north\ offset\ [arcsec]$", fontsize=15)
    if savepath is not None:
        fig.savefig(savepath, dpi=200, bbox_inches="tight")
    return fig, axes




def plot_image_transit_scans(
    flux,
    metadata=None,
    scan_angles=None,
    max_scans=8,
    ax=None,
    ccd_stat="mean",
    alpha=0.85,
):
    """Plot simulated Gaia scans as flux versus AL coordinate eta."""
    import matplotlib.pyplot as plt

    flux = np.asarray(flux, dtype=float)
    if flux.ndim == 2:
        flux = flux[None, ...]
    if flux.ndim != 3:
        raise ValueError("flux must have shape (n_CCD, n_AL) or (n_epoch, n_CCD, n_AL)")

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure

    if isinstance(metadata, (list, tuple)) and len(metadata) > 0:
        eta_centers = np.asarray(metadata[0]["eta_centers"])
    elif isinstance(metadata, dict):
        eta_centers = np.asarray(metadata["eta_centers"])
    else:
        eta_centers = np.arange(flux.shape[-1])

    n_plot = min(max_scans, flux.shape[0])
    colors = plt.cm.viridis(np.linspace(0, 1, n_plot))
    for i in range(n_plot):
        profile = np.nanmean(flux[i], axis=0) if ccd_stat == "mean" else np.nansum(flux[i], axis=0)
        label = f"scan {i}"
        if scan_angles is not None:
            label += f" ({np.rad2deg(scan_angles[i]):.1f} deg)"
        ax.plot(eta_centers, profile, marker="o", ms=3, lw=1.1, color=colors[i], alpha=alpha, label=label)

    ax.set_xlabel(r"$\eta\ [\rm arcsec]$")
    ax.set_ylabel(
        r"$\rm mean\ CCD\ flux\ [e^-\,s^{-1}]$"
        if ccd_stat == "mean"
        else r"$\rm summed\ CCD\ flux\ [e^-\,s^{-1}]$"
    )
    ax.set_title("simulated Gaia AL samples")
    ax.legend(fontsize=7, ncols=2)
    return fig, ax


def plot_transit_diagnostic_grid(
    sources,
    source_id,
    image,
    wcs,
    wcs_dx,
    wcs_dy,
    x_recon,
    n_side,
    fov,
    flux,
    transit_metadata,
    scan_angles=None,
    context_fov=3.0,
    truth_cmap="gray_r",
    recon_cmap="gray_r",
    stretch="log",
    vmin_percentile=1,
    vmax_percentile=99.5,
    max_scan_profiles=8,
    max_geometry_scans=100,
    show_gaia_sources=True,
    gaia_source_marker_size=70,
    image_label="Image",
):
    """Make a diagnostic grid for image-based Gaia transit simulations."""
    import matplotlib.pyplot as plt


    truth_image, truth_extent = sample_image_at_source(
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
    recon_image = np.asarray(x_recon, dtype=float).reshape(n_side, n_side)
    recon_display = np.clip(recon_image, 0, None)
    recon_extent = [-fov / 2, fov / 2, -fov / 2, fov / 2]

    context_pixel_size = fov / n_side
    context_n_side = max(16, int(np.round(context_fov / context_pixel_size)))
    context_image, context_extent = sample_image_at_source(
        sources,
        source_id,
        image,
        wcs,
        wcs_dx=wcs_dx,
        wcs_dy=wcs_dy,
        fov=context_fov,
        n_side=context_n_side,
        clip_negative=True,
    )

    truth_norm = display_norm(truth_image, stretch=stretch, vmin_percentile=vmin_percentile, vmax_percentile=vmax_percentile)
    recon_norm = display_norm(recon_display, stretch=stretch, vmin_percentile=vmin_percentile, vmax_percentile=vmax_percentile)
    context_norm = display_norm(context_image, stretch=stretch, vmin_percentile=vmin_percentile, vmax_percentile=vmax_percentile)

    fig, axes = plt.subplots(2, 2, figsize=(11, 11), constrained_layout=True)
    ax_truth, ax_recon = axes[0]
    ax_context, ax_scans = axes[1]

    truth_im = ax_truth.imshow(truth_image, origin="lower", extent=truth_extent, cmap=truth_cmap, norm=truth_norm)
    recon_im = ax_recon.imshow(recon_display, origin="lower", extent=recon_extent, cmap=recon_cmap, norm=recon_norm)
    context_im = ax_context.imshow(context_image, origin="lower", extent=context_extent, cmap=truth_cmap, norm=context_norm)

    for ax, title, panel_fov in [
        (ax_truth, f"{image_label} truth", fov),
        (ax_recon, "Gaia reconstruction", fov),
        (ax_context, f"{image_label} context ({context_fov:g} arcsec)", context_fov),
    ]:
        ax.scatter([0], [0], s=45, facecolors="none", edgecolors="tab:cyan", linewidths=1.1)
        ax.set_title(title)
        ax.set_xlabel(r"$\rm east\ offset\ [arcsec]$")
        ax.set_ylabel(r"$\rm north\ offset\ [arcsec]$")
        ax.set_xlim(-panel_fov / 2, panel_fov / 2)
        ax.set_ylim(-panel_fov / 2, panel_fov / 2)
        ax.set_aspect("equal", adjustable="box")

    if show_gaia_sources:
        small_neighbors = gaia_sources_in_fov(sources, source_id, fov, include_reference=False)
        context_neighbors = gaia_sources_in_fov(sources, source_id, context_fov, include_reference=False)
        for ax in (ax_truth, ax_recon):
            if len(small_neighbors) > 0:
                ax.scatter(
                    small_neighbors["east_arcsec"],
                    small_neighbors["north_arcsec"],
                    s=gaia_source_marker_size,
                    facecolors="none",
                    edgecolors="cyan",
                    linewidths=1.0,
                    alpha=0.9,
                )
        if len(context_neighbors) > 0:
            ax_context.scatter(
                context_neighbors["east_arcsec"],
                context_neighbors["north_arcsec"],
                s=gaia_source_marker_size,
                facecolors="none",
                edgecolors="cyan",
                linewidths=0.9,
                alpha=0.85,
            )

    draw_scan_geometry(ax_truth, scan_angles, fov, ac_window=None, max_scans=max_geometry_scans, color="cyan", alpha=0.22)

    plot_image_transit_scans(
        flux,
        transit_metadata,
        scan_angles=scan_angles,
        max_scans=max_scan_profiles,
        ax=ax_scans,
    )

    fig.colorbar(truth_im, ax=ax_truth, label=r"$\rm flux\ [e^-\,s^{-1}\,pix^{-1}]$", shrink=0.82)
    fig.colorbar(recon_im, ax=ax_recon, label=r"$\rm flux\ [e^-\,s^{-1}\,pix^{-1}]$", shrink=0.82)
    fig.colorbar(context_im, ax=ax_context, label=r"$\rm flux\ [e^-\,s^{-1}\,pix^{-1}]$", shrink=0.82)
    fig.suptitle(f"Gaia DR3 {int(source_id)}", y=1.02)
    return fig, axes




def plot_psf_map(psf_2d, u_pix, v_pix, *, ax=None, vmin=-6., vmax=None, cmap="gray_r",
                 title=None, colorbar=True, units="pix", pixel_grid=False, grid_kw=None, stretch="log10"):
    """log10 PSF image, AC vertical vs AL horizontal (cf. Rowell+21 Fig. 4).
    "pix^-1" follows Rowell+21: flux fraction per pixel, one pixel = one AL x AC cell.

    u_pix, v_pix are always in AL / AC pixels. units="arcsec" plots both axes in arcsec
    with equal aspect (1" is the same length on both axes); pixel_grid=True overlays the
    CCD pixel boundaries (pixels centred on the source, edges at half-integer pixels).

    stretch="log10" (default) plots log10(PSF) with vmin/vmax in dex; stretch="log" plots the PSF
    itself with a logarithmic colour stretch (LogNorm), vmin/vmax then in PSF units [pix^-1]."""


    if units not in ("pix", "arcsec"):
        raise ValueError("units must be 'pix' or 'arcsec'")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    sx, sy = (AL_PIXEL_ARCSEC, AC_PIXEL_ARCSEC) if units == "arcsec" else (1., 1.)
    if stretch == "log":
        from matplotlib.colors import LogNorm
        img = np.clip(psf_2d, vmin * 1e-3, None)
        color_kw = dict(norm=LogNorm(vmin=vmin, vmax=vmax))
        cbar_label = r"$\rm normalized\ PSF$"
    elif stretch == "log10":
        img = np.log10(np.clip(psf_2d, 10.**(vmin - 3), None))
        color_kw = dict(vmin=vmin, vmax=vmax)
        cbar_label = r"$\log_{10} (\rm PSF\, [pix^{-1}])$"
    else:
        raise ValueError("stretch must be 'log10' or 'log'")
    mesh = ax.pcolormesh(np.asarray(u_pix) * sx, np.asarray(v_pix) * sy, img, cmap=cmap,
                         shading="nearest", rasterized=True, **color_kw)
    if pixel_grid:
        kw = dict(color="w", lw=0.3, alpha=0.35)
        kw.update(grid_kw or {})
        for edges, scale, line in ((np.arange(np.floor(np.min(u_pix)), np.ceil(np.max(u_pix)) + 1) + .5, sx, ax.axvline),
                                   (np.arange(np.floor(np.min(v_pix)), np.ceil(np.max(v_pix)) + 1) + .5, sy, ax.axhline)):
            for e in edges:
                line(e * scale, **kw)
    unit = r"arcsec" if units == "arcsec" else r"pix"
    ax.set_xlabel(rf"$\rm AL\ [{unit}]$")
    ax.set_ylabel(rf"$\rm AC\ [{unit}]$")
    ax.set_aspect("equal" if units == "arcsec" else "auto")
    if title:
        ax.set_title(title)
    if colorbar:
        ax.figure.colorbar(mesh, ax=ax, label=cbar_label)
    return ax, mesh


def plot_lsf_profiles(model, *, al_range=(-15, 15), ac_range=(-10, 10), compare_moffat=True,
                      fwhm_arcsec=GAIA_FWHM_ARCSEC, beta=DEFAULT_MOFFAT_BETA):
    """1D AL and AC LSFs (pixel-integrated, log scale), with the circular Moffat for reference."""


    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, axis, rng, pix in ((axes[0], "al", al_range, AL_PIXEL_ARCSEC),
                               (axes[1], "ac", ac_range, AC_PIXEL_ARCSEC)):
        x = np.linspace(*rng, 2001)
        lsf = model.al_lsf(x) if axis == "al" else model.ac_lsf(x)
        ax.semilogy(x, lsf, color="k", label=f"Gaia model (FWHM {model.fwhm_pix(axis):.2f} pix)")
        if compare_moffat:
            # project the circular Moffat onto this axis, averaged over one pixel
            psf = PSFConfig(DEFAULT_PSF_MODEL, beta)
            sub = (np.arange(16) + .5) / 16 - .5
            m = psf.lsf((x[:, None] + sub) * pix, fwhm_arcsec).mean(1) * pix
            ax.semilogy(x, m, color="C1", ls="--", label=f"circular Moffat, FWHM {fwhm_arcsec}\"")
        ax.set_xlabel(f"{axis.upper()} [pix]")
        ax.set_ylabel(f"{axis.upper()} LSF [pix$^{{-1}}$]")
        ax.set_ylim(1e-6, 1.5)
        ax.legend(fontsize=8)
    fig.suptitle(f"$\\nu_\\mathrm{{eff}}$ = {model.nu_eff} $\\mu$m$^{{-1}}$ "
                 f"(T$_\\mathrm{{eff}}$ ~ {model.teff:.0f} K)", fontsize=10)
    fig.tight_layout()
    return fig, axes


def plot_scan_profiles(scan_flux_sets, scan_angle_sets, titles, *, model_flux_sets=None,
                       truth_offsets=(), delta_eta=AL_SAMPLE_ARCSEC, max_overlay=6,
                       cmap="gray_r", savepath=None):
    """Simulated AL profiles for each scan set.

    Sets with <= ``max_overlay`` scans: each scan's 8 CCD samples (points) with
    the noiseless profile (steps, from ``model_flux_sets``). Larger sets: CCD-mean
    profile vs scan angle as an image (sinogram). Dashed lines/curves mark each
    source's AL position eta = east sin(psi) + north cos(psi).
    """

    n = len(scan_flux_sets)
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 3.8), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for k, (ax, flux, angles, title) in enumerate(zip(axes, scan_flux_sets, scan_angle_sets, titles)):
        flux, angles = np.asarray(flux, float), np.asarray(angles, float)
        n_al = flux.shape[-1]
        edges = (np.arange(n_al + 1) - n_al / 2) * delta_eta
        centers = .5 * (edges[1:] + edges[:-1])
        if len(angles) <= max_overlay:
            for s, psi in enumerate(angles):
                color = f"C{s}"
                if model_flux_sets is not None:
                    ax.stairs(model_flux_sets[k][s], edges, color=color, lw=1.2)
                ax.plot(np.broadcast_to(centers, flux[s].shape).T, flux[s].T, ".", color=color,
                        ms=3, alpha=.6)
                ax.plot([], [], ".-", color=color, label=rf"$\psi = {np.degrees(psi):.0f}^\circ$")
                for east, north in truth_offsets:
                    ax.axvline(east * np.sin(psi) + north * np.cos(psi), color=color, ls=":", lw=.8)
            ax.set_xlabel(r"$\eta\ \rm [arcsec]$", fontsize=15)
            ax.legend(frameon=False, fontsize=10)
            if k == 0:
                ax.set_ylabel(r"$\rm flux\ [e^-\,s^{-1}\,sample^{-1}]$", fontsize=15)
        else:
            order = np.argsort(angles)
            psi_deg = np.degrees(angles[order])
            dpsi = np.median(np.diff(psi_deg)) if len(psi_deg) > 1 else 1.
            im = ax.imshow(flux.mean(axis=1)[order], origin="lower", aspect="auto", cmap=cmap,
                           extent=(edges[0], edges[-1], psi_deg[0] - dpsi / 2, psi_deg[-1] + dpsi / 2))
            fig.colorbar(im, ax=ax, shrink=.9, label=r"$\rm flux\ [e^-\,s^{-1}\,sample^{-1}]$")
            grid = np.radians(np.linspace(psi_deg[0], psi_deg[-1], 400))
            for east, north in truth_offsets:
                ax.plot(east * np.sin(grid) + north * np.cos(grid), np.degrees(grid), color="C3",
                        ls=":", lw=.8)
            ax.set_xlim(edges[0], edges[-1])
            ax.set_xlabel(r"$\eta\ \rm [arcsec]$", fontsize=15)
            ax.set_ylabel(r"$\psi\ \rm [deg]$", fontsize=15)
        ax.set_title(title, fontsize=15)
    if savepath is not None:
        fig.savefig(savepath, dpi=200, bbox_inches="tight")
    return fig, axes


def plot_scan_angle_polar(windows, n_bins=36, title='Scan-axis orientation (θ mod 180°)', ax=None):
    """Undirected 0–180° coverage as a horizontal upper semicircle; uniform radius 1.

    Count each transit once using AF4, or the closest available AF CCD if AF4
    is missing. Fold directions modulo 180° without duplicating transits.
    This affects only the diagnostic; directed angles in RL remain unchanged.
    """
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError('n_bins must be a positive integer.')
    representatives = {}
    for w in windows:
        if (w['kind'] == 'missing' or w.get('acq', 0) & 0x80
                or not np.isfinite(w['angle'])):
            continue
        previous = representatives.get(w['transit_id'])
        if previous is None or abs(w['af']-4) < abs(previous['af']-4):
            representatives[w['transit_id']] = w
    angles = np.array([w['angle'] % 180 for w in representatives.values()])
    if not angles.size:
        raise ValueError('No available transits with finite scan angles.')
    edges = np.linspace(0., 180., n_bins+1)
    counts, _ = np.histogram(angles, bins=edges)
    relative = counts/(angles.size/n_bins)
    centres = .5*(edges[:-1]+edges[1:])
    histogram = Table(dict(angle_deg=centres, count=counts, relative_to_uniform=relative))
    histogram.meta.update(n_transits=int(angles.size), bin_width_deg=180./n_bins,
                          angle_reference='scan axis modulo 180 deg; 0=N/S, 90=E/W',
                          period_deg=180.,
                          representative='AF4 or nearest available AF CCD; one per transit',
                          normalization='count / (n_transits / n_bins)',
                          antipodal_duplication=False)

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5), subplot_kw={'projection': 'polar'},
                               constrained_layout=True)
    else:
        if ax.name != 'polar':
            raise ValueError('ax must be a polar axis.')
        fig = ax.figure
    ax.set_theta_zero_location('W')
    ax.set_theta_direction(-1)
    theta = np.linspace(0, np.pi, 181)
    ax.fill(theta, np.ones_like(theta), color='tab:blue', alpha=.25,
            label='Uniform coverage (radius 1)', zorder=1)
    ax.plot(theta, np.ones_like(theta), color='tab:blue', alpha=.5, lw=.8, zorder=2)
    ax.bar(np.deg2rad(centres), relative, width=np.pi/n_bins, bottom=0,
           color='tab:orange', edgecolor='tab:orange', linewidth=.25, zorder=3)
    ax.set_thetamin(0)
    ax.set_thetamax(180)
    ax.set_thetagrids(np.arange(0, 181, 45))
    ax.set_rlabel_position(22.5)
    ax.set_ylim(0, max(1.15, 1.08*relative.max()))
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_title(f'{title}\n{angles.size} transits; {180/n_bins:g}° bins; radius = count / uniform',
                 pad=22)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.08), frameon=False)
    return fig, histogram


def plot_diagnostics(windows):
    """Overview of every AF window; raw strips/images are plotted separately."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for kind, color in [('1D', 'tab:blue'), ('2D', 'tab:orange'), ('missing', '0.6')]:
        axes[0, 0].plot(range(1, 10),
                        [sum(w['af'] == af and w['kind'] == kind for w in windows)
                         for af in range(1, 10)], 'o-', label=kind, color=color)
    axes[0, 0].set(xlabel='AF CCD', ylabel='Windows', title='All downloaded AF windows')
    axes[0, 0].legend()
    for kind, ax in [('1D', axes[0, 1]), ('2D', axes[0, 2])]:
        for w in windows:
            if w['kind'] != kind:
                continue
            y = w['profile']
            peak = np.nanmax(np.abs(y)) if np.isfinite(y).any() else 0.
            scale = w['scale'] if np.isfinite(w['scale']) else .0589
            if peak > 0:
                ax.plot((np.arange(y.size)-(y.size-1)/2)*scale, y/peak, alpha=.2, lw=.6)
        ax.set(xlabel='AL offset from window centre [arcsec]', ylabel='Profile / raw peak',
               title='All 1D AF profiles' if kind == '1D' else 'All 2D AF windows, summed across AC')
    available = [w for w in windows if w['kind'] != 'missing']
    angles = [w['angle'] % 180 for w in available if np.isfinite(w['angle'])]
    axes[1, 0].hist(angles, bins=np.linspace(0, 180, 19))
    axes[1, 0].set(xlabel='Scan orientation mod 180° [deg]', ylabel='CCD windows',
                   title='Observed CCD scan-angle coverage')
    gates, counts = np.unique([w['gate'] & 15 for w in available], return_counts=True)
    axes[1, 1].bar(gates, counts)
    axes[1, 1].set(xlabel='Gate number', ylabel='CCD windows', title='Exposure/gate mix')
    charges = [np.nansum(w['profile']) for w in available]
    axes[1, 2].hist([v for v in charges if v > 0], bins=30)
    axes[1, 2].set_xscale('log')
    axes[1, 2].set(xlabel='Raw summed electrons per CCD window', ylabel='Windows',
                   title='Brightness and exposure variation')
    return fig


def plot_all_transits(transits, output_dir, per_page=8, show=True):
    """Save/display every SM+AF strip, paginated so no transits are omitted."""
    import epoch_image_visualiser as eiv
    if per_page < 1:
        raise ValueError('per_page must be positive.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for start in range(0, len(transits), per_page):
        part = transits[start:start+per_page]
        fig = eiv.plot_samples(part, max_transits=len(part))
        path = output_dir/f'windows_{start:04d}_{start+len(part)-1:04d}.png'
        fig.savefig(path, dpi=140)
        if show:
            plt.show()
        plt.close(fig)
        paths.append(path)
    return paths


def plot_registration(samples):
    """Show native marginal profiles in raw and registered coordinates, without resampling.

    Alignment at fitted zero is by construction; this plot does not estimate
    centroid accuracy. Each curve is peak-normalized only for display.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    counts = [0, 0]
    for p in samples:
        signal = p['observed']-p['background']
        al = signal.sum(axis=0) if signal.ndim == 2 else signal
        marginals = [(0, al, p['centre'], p['scale'])]
        if signal.ndim == 2:
            marginals.append((1, signal.sum(axis=1), p['ac_centre'], p['ac_scale']))
        for row, y, centre, scale in marginals:
            peak = np.max(y)
            if peak <= 0:
                continue
            index = np.arange(y.size)
            axes[row, 0].plot((index-(y.size-1)/2)*scale*1000, y/peak,
                              color=['tab:blue', 'tab:orange'][row], alpha=.12, lw=.6)
            axes[row, 1].plot((index-centre)*scale*1000, y/peak,
                              color=['tab:blue', 'tab:orange'][row], alpha=.12, lw=.6)
            counts[row] += 1
    for row, name in enumerate(['AL', 'AC']):
        for column in range(2):
            ax = axes[row, column]
            ax.axvline(0, color='black', ls='--', lw=.8)
            ax.set(xlabel=f'{name} offset [mas]', ylabel='Background-subtracted profile / peak',
                   title=f'{counts[row]} {name} profiles: '+
                         ('window-centred coordinates' if column == 0 else 'fitted-peak coordinates used by A'))
    fig.suptitle('Window jitter and registration — native samples retained; no interpolation')
    return fig


def display_norm(image_values, stretch="log", vmin_percentile=1, vmax_percentile=99.8):
    """Robust display normalization that does not saturate sparse stellar images."""
    from matplotlib.colors import LogNorm, Normalize

    values = np.asarray(image_values, dtype=float)
    finite = values[np.isfinite(values)]
    if stretch == "log":
        finite = finite[finite > 0]
    if finite.size == 0:
        return Normalize(vmin=0, vmax=1)

    vmin = np.nanpercentile(finite, vmin_percentile)
    vmax = np.nanpercentile(finite, vmax_percentile)
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = np.nanmax(finite)
    if stretch == "log":
        vmin = max(vmin, np.nextafter(0, 1))
        if vmax <= vmin:
            vmax = vmin * 10
        return LogNorm(vmin=vmin, vmax=vmax)
    if stretch == "asinh":
        if vmax <= vmin:
            vmax = vmin + 1
        return ImageNormalize(vmin=vmin, vmax=vmax, stretch=AsinhStretch())
    if stretch == "linear":
        if vmax <= vmin:
            vmax = vmin + 1
        return Normalize(vmin=vmin, vmax=vmax)
    raise ValueError("stretch must be 'log', 'asinh', or 'linear'")


def draw_scan_geometry(ax, scan_angles, fov, ac_window=None, max_scans=6, color="cyan", alpha=0.25, lw=0.7):
    """Draw AL center lines and optional AC-window edges on an east/north axes."""
    if scan_angles is None:
        return
    radius = np.hypot(fov, fov)
    for psi in np.asarray(scan_angles)[:max_scans]:
        al_dir = np.array([np.sin(psi), np.cos(psi)])
        ax.plot(
            [-radius * al_dir[0], radius * al_dir[0]],
            [-radius * al_dir[1], radius * al_dir[1]],
            color=color,
            alpha=alpha,
            lw=lw,
        )


def plot_gaia_source_window(
    sources,
    source_id,
    image,
    wcs,
    wcs_dx=0.0,
    wcs_dy=0.0,
    window_arcsec=1.0,
    ax=None,
    cmap="gray_r",
    percentile=99.5,
    stretch="log",
    image_label="Image",
):
    """Plot an image cutout centered on a Gaia DR3 source."""

    import matplotlib.pyplot as plt

    source_id = int(source_id)
    idx = source_index(sources, source_id)
    x0_raw, y0_raw = wcs.world_to_pixel_values(float(sources[idx]["ra"]), float(sources[idx]["dec"]))
    x0 = float(x0_raw + wcs_dx)
    y0 = float(y0_raw + wcs_dy)
    if not np.isfinite(x0) or not np.isfinite(y0):
        raise ValueError(f"source_id={source_id} does not project to finite image pixels")

    pixel_scale_arcsec = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0
    half_width_pix = 0.5 * window_arcsec / pixel_scale_arcsec

    x_min = max(0, int(np.floor(x0 - half_width_pix)))
    x_max = min(image.shape[1], int(np.ceil(x0 + half_width_pix)) + 1)
    y_min = max(0, int(np.floor(y0 - half_width_pix)))
    y_max = min(image.shape[0], int(np.ceil(y0 + half_width_pix)) + 1)
    cutout = image[y_min:y_max, x_min:x_max]

    extent = [
        (x_min - x0) * pixel_scale_arcsec,
        (x_max - 1 - x0) * pixel_scale_arcsec,
        (y_min - y0) * pixel_scale_arcsec,
        (y_max - 1 - y0) * pixel_scale_arcsec,
    ]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    stretch_options = {"asinh": AsinhStretch, "log": LogStretch}
    try:
        stretch_obj = stretch_options[stretch.lower()]()
    except KeyError:
        raise ValueError("stretch must be either 'asinh' or 'log'") from None

    norm = ImageNormalize(cutout, interval=PercentileInterval(percentile), stretch=stretch_obj)
    ax.imshow(cutout, origin="lower", cmap=cmap, norm=norm, extent=extent)
    ax.scatter([0], [0], s=45, facecolors="none", edgecolors="tab:cyan", linewidths=1.1)
    ax.set_xlim(-window_arcsec / 2, window_arcsec / 2)
    ax.set_ylim(-window_arcsec / 2, window_arcsec / 2)
    ax.set_aspect("equal")
    ax.set_xlabel("Image x offset from Gaia source [arcsec]")
    ax.set_ylabel("Image y offset from Gaia source [arcsec]")
    ax.set_title(f"Gaia {source_id} - {image_label} ({stretch.lower()} stretch)")
    plt.colorbar(ax.images[0], ax=ax, label=r"$\rm flux\ [e^-\, s^{-1}\, pixel^{-1}]$")

    row = sources[idx]
    print(
        f"source_id={source_id}  G={row['phot_g_mean_mag']:.3f}  "
        f"RA={row['ra']:.8f} deg  Dec={row['dec']:.8f} deg  "
        f"pixel=({x0:.2f}, {y0:.2f})  scale={pixel_scale_arcsec:.4f} arcsec/pix"
    )
    return fig, ax, cutout


# Shared plotting defaults. Nothing changes globally until apply_style() is called.
def style(*, usetex=True, axis_linewidth=1.2, label_size=12, tick_size=10,
          title_size=15, font_size=12, **overrides):
    """Return a Matplotlib context for the project's common figure style.

    Example: ``with plot.style(usetex=True): ...``. TeX requires a local TeX
    installation. Pass ``usetex=False`` for environments without it.
    ``overrides`` accepts additional rcParams through a dictionary expansion.
    """
    return plt.rc_context(style_parameters(usetex=usetex, axis_linewidth=axis_linewidth,
        label_size=label_size, tick_size=tick_size, title_size=title_size,
        font_size=font_size, **overrides))


def style_parameters(*, usetex=True, axis_linewidth=1.2, label_size=12,
                     tick_size=10, title_size=15, font_size=12, **overrides):
    """Build the shared rcParams, including outlines, ticks and label sizes."""
    params={'text.usetex':usetex, 'font.family':'serif',
        'font.serif':['Computer Modern Roman'] if usetex else ['DejaVu Serif'],
        'font.size':font_size, 'axes.linewidth':axis_linewidth,
        'axes.labelsize':label_size, 'axes.titlesize':title_size,
        'xtick.labelsize':tick_size, 'ytick.labelsize':tick_size,
        'xtick.major.width':axis_linewidth, 'ytick.major.width':axis_linewidth,
        'xtick.direction':'in', 'ytick.direction':'in',
        'xtick.top':True, 'ytick.right':True, 'figure.dpi':120}
    params.update(overrides)
    return params


def apply_style(**kwargs):
    """Apply the shared style globally, e.g. once in a notebook setup cell."""
    plt.rcParams.update(style_parameters(**kwargs))


def direct_image_geometry(image, wcs, target, *, east_limits=(-1.5,2.5), north_limits=(-1.5,2.5)):
    """Native pixel edges and a surrounding-sky asinh stretch in sky offsets."""
    from matplotlib.colors import AsinhNorm
    yc,xc=np.mgrid[-.5:image.shape[0],-.5:image.shape[1]]
    edges=wcs.pixel_to_world(xc,yc).transform_to(target.skyoffset_frame())
    yy,xx=np.indices(image.shape)
    centres=wcs.pixel_to_world(xx,yy).transform_to(target.skyoffset_frame())
    east,north=centres.lon.arcsec,centres.lat.arcsec
    field=(east>=east_limits[0])&(east<=east_limits[1])&(north>=north_limits[0])&(north<=north_limits[1])
    if not np.any(field) or np.mean(np.isfinite(image[field]))<.95:
        raise ValueError('Direct image does not cover the full final field.')
    radius=np.hypot(east,north)
    # Fit neither astrometry nor a PSF: use only a robust surrounding-sky display level.
    sky=(radius>=4)&(radius<=5.5)&np.isfinite(image)
    background=float(np.median(image[sky]))
    noise=float(1.4826*np.median(np.abs(image[sky]-background)))
    low=background-noise;high=float(np.nanpercentile(image[field],99.8))
    norm=AsinhNorm(linear_width=.05*max(high-low,1.e-12),vmin=low,vmax=high)
    return edges.lon.arcsec,edges.lat.arcsec,norm,dict(background=background,noise_mad=noise,
        vmin=low,vmax=high,linear_width=norm.linear_width,finite_fraction=float(np.mean(np.isfinite(image[field]))))


def plot_sky_comparison(direct_images, reconstruction, target, *,
                        east_limits=(-1.5,2.5), north_limits=(-1.5,2.5),
                        reconstruction_title='Gaia2D', title=None, cmap='magma',
                        coverage_fraction=.10, figsize=(10,5), style_kwargs=None):
    """Compare native WCS images and a reconstructed tangent-plane sky.

    ``direct_images`` contains (title, image, WCS) tuples. No image is resampled
    and no astrometric shift is fitted. Each panel has an independent asinh
    stretch. Return (figure, axes, display_metadata); saving is the caller's job.
    """
    from matplotlib.colors import AsinhNorm
    if not 0 <= coverage_fraction <= 1:
        raise ValueError('coverage_fraction must be between zero and one.')
    coords=np.asarray(reconstruction['coords'])
    image=np.asarray(reconstruction['image'])
    coverage=np.asarray(reconstruction['coverage'])
    if (coords.ndim!=1 or len(coords)<2 or image.shape!=(len(coords),len(coords))
            or coverage.shape!=image.shape or not np.isfinite(image).all()
            or not np.isfinite(coverage).all() or coverage.max()<=0
            or np.any(np.diff(coords)<=0) or not np.allclose(np.diff(coords),np.diff(coords)[0])):
        raise ValueError('Require a finite square reconstruction with a regular sky grid and positive coverage.')
    support=coverage>=coverage_fraction*coverage.max()
    east,north=np.meshgrid(coords,coords)
    field=(east>=east_limits[0])&(east<=east_limits[1])&(north>=north_limits[0])&(north<=north_limits[1])
    if not np.any(support&field):raise ValueError('No supported reconstruction pixels in the display field.')
    peak=float(np.max(image[support&field]))
    if peak<=0:raise ValueError('No positive reconstructed intensity in the display field.')
    norm=AsinhNorm(linear_width=.01*peak,vmin=0,vmax=peak)
    step=float(np.diff(coords)[0])
    extent=[coords[0]-step/2,coords[-1]+step/2]*2
    direct_metadata=[]
    with style(**(style_kwargs or {})):
        fig,axes=plt.subplots(1,len(direct_images)+1,figsize=figsize,sharex=True,sharey=True,
                              constrained_layout=True,squeeze=False)
        axes=axes[0]
        for ax,(label,values,wcs) in zip(axes,direct_images):
            e,n,stretch,metadata=direct_image_geometry(values,wcs,target,
                east_limits=east_limits,north_limits=north_limits)
            ax.pcolormesh(e,n,np.ma.masked_invalid(values),shading='flat',cmap=cmap,
                          norm=stretch,rasterized=True)
            ax.set_title(label,pad=10)
            direct_metadata.append(metadata)
        axes[-1].imshow(np.ma.masked_where(~support,image),origin='lower',extent=extent,
                        cmap=cmap,norm=norm,interpolation='nearest')
        axes[-1].set_title(reconstruction_title,pad=10)
        for ax in axes:
            ax.set(xlim=east_limits[::-1],ylim=north_limits,aspect='equal',xlabel='East offset [arcsec]')
            ax.set_xticks([-1,0,1,2]);ax.set_yticks([-1,0,1,2])
            ax.tick_params(direction='in',top=True,right=True,length=4)
        axes[0].set_ylabel('North offset [arcsec]')
        if title:fig.suptitle(title,fontsize=18,fontweight='medium')
    return fig,axes,dict(direct_stretches=direct_metadata,
        reconstruction_stretch=dict(kind='asinh',vmin=0,vmax=peak,linear_width=.01*peak),
        display_coverage_fraction=coverage_fraction,east_limits_arcsec=list(east_limits),
        north_limits_arcsec=list(north_limits),orientation='north up, east left',
        independent_stretches=True,common_flux_calibration=False,scale_bars=False,cmap=cmap,
        style=style_parameters(**(style_kwargs or {})))


def plot_psf_sample_overlap(*, fov=1, al_width=.0589, ac_width=2.12):
    """Visualize a shifted mean ePSF and its response in one native AL sample.

    Top panels show the already pixel-integrated effective PSF, not an optical
    PSF density. Curves use exactly the 12-physical-AC-pixel sum used in A.
    Responses are relative to a source pixel at the sample centre.
    """
    from gaia2d.instrument.psf import MeanPSF2D
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    if min(al_width,ac_width)<=0:raise ValueError('Sample dimensions must be positive.')
    model=MeanPSF2D(fov)
    ac_scale=ac_width/12
    baseline=float(model.binned_response(0.,0.))
    def response(al,ac):
        return model.binned_response(-np.asarray(al)/al_width,-np.asarray(ac)/ac_scale)/baseline
    cases=[('Centred',0.,0.),('At the AC edge',0.,ac_width/2),
           ('Outside the AC edge',0.,ac_width/2+.25),('Outside the AL edge',2*al_width,0.)]
    ac=np.linspace(-2.,2.,650);al=np.linspace(-.8,.8,300)
    ac_grid,al_grid=np.meshgrid(ac,al)
    ac_move=np.linspace(-2.1,2.1,1500);al_move=np.linspace(-.55,.55,1500)
    with style():
        fig=plt.figure(figsize=(14,8),layout='constrained')
        gs=fig.add_gridspec(2,4,height_ratios=[1.3,1])
        panels=[fig.add_subplot(gs[0,i]) for i in range(4)]
        values=[]
        for ax,(label,source_al,source_ac) in zip(panels,cases):
            psf_values=model.pixel_response((al_grid-source_al)/al_width,(ac_grid-source_ac)/ac_scale)
            mesh=ax.pcolormesh(ac_grid,al_grid,np.ma.masked_less_equal(psf_values/model.values.max(),0.),
                cmap='magma',norm=LogNorm(vmin=1.e-4,vmax=1),shading='auto',rasterized=True)
            ax.set_facecolor(plt.get_cmap('magma')(0))
            ax.add_patch(Rectangle((-ac_width/2,-al_width/2),ac_width,al_width,
                fill=False,edgecolor='#56e3d5',linewidth=1.8,zorder=4))
            ax.plot(source_ac,source_al,marker='+',color='white',markersize=10,mew=1.6,zorder=5)
            relative=float(response(source_al,source_ac));values.append(relative)
            ax.text(.04,.95,rf'Sample response: {100*relative:.1f}\%',transform=ax.transAxes,
                va='top',color='white',fontsize=10,bbox=dict(facecolor='black',alpha=.45,edgecolor='none'))
            ax.set(title=label,xlabel='AC offset [arcsec]',xlim=(-2,2),ylim=(-.8,.8),aspect='equal')
            ax.set_xticks([-2,-1,0,1,2]);ax.set_yticks([-.5,0,.5])
        panels[0].set_ylabel('AL offset [arcsec]')
        fig.colorbar(mesh,ax=panels,shrink=.7,pad=.015,label='Effective PSF / peak')
        ax_ac=fig.add_subplot(gs[1,:2]);ax_al=fig.add_subplot(gs[1,2:])
        for ax,offset,curve,width,label in [
            (ax_ac,ac_move,response(0.,ac_move),ac_width,'AC'),
            (ax_al,al_move,response(al_move,0.),al_width,'AL')]:
            ax.axvspan(-width/2,width/2,color='.85',alpha=.6,label='Pixel centre inside sample')
            ax.plot(offset,curve,color='C0',lw=2,label='PSF-weighted response')
            ax.axvline(-width/2,color='.4',ls='--',lw=1);ax.axvline(width/2,color='.4',ls='--',lw=1)
            ax.set(xlabel=f'Image pixel {label} offset [arcsec]',ylabel='Relative contribution to sample',
                title=f'Moving the pixel in {label}',xlim=(offset[0],offset[-1]),ylim=(0,1.08))
            ax.grid(axis='y',alpha=.2)
        for k in [0,1,2]:
            ax_ac.plot(cases[k][2],values[k],'o',color='C1',ms=6,zorder=5)
        ax_al.plot(cases[3][1],values[3],'o',color='C1',ms=6,zorder=5)
        ax_ac.legend(loc='lower center',fontsize=9)
        fig.suptitle('One AL sample: PSF overlap as the source pixel moves',fontsize=18)
        fig.supxlabel(r'Cyan outline: one $0.059^{\prime\prime}\times2.12^{\prime\prime}$ AL/AC sample; '
                      r'white $+$: source pixel. Fixed intrinsic flux; centred response $=1$.',fontsize=11)
    metadata=dict(fov=fov,al_width_arcsec=al_width,ac_width_arcsec=ac_width,
        response_normalization='sample response at source AL=AC=0',
        centred_response=baseline,model='digitized mean G0 effective PSF; sum 12 physical AC pixels',
        cases=[dict(label=c[0],source_al_arcsec=c[1],source_ac_arcsec=c[2],relative_response=v)
               for c,v in zip(cases,values)])
    return fig,metadata


def plot_reconstruction_comparison(results, titles, *, east_limits=(-1.5,2.5),
                                  north_limits=(-1.5,2.5), coverage_fraction=.1,
                                  cmap='magma', title=None, scale='asinh', log_vmin_fraction=1.e-3):
    """Compare results with common coverage and shared colour normalization.

    scale: 'log', 'asinh' or 'linear'. For log, log_vmin_fraction sets the
    positive display floor relative to the common peak (1e-3 = three decades).
    Values below that floor are displayed at the lowest colour; arrays are not
    changed. cmap independently selects the palette.
    """
    from matplotlib.colors import AsinhNorm, LogNorm, Normalize
    if scale not in ('log','asinh','linear'):raise ValueError('scale must be log, asinh or linear.')
    if scale=='log' and not 0<log_vmin_fraction<1:
        raise ValueError('log_vmin_fraction must be between zero and one.')
    if len(results)!=len(titles) or not results:raise ValueError('Provide matching results and titles.')
    coords=np.asarray(results[0]['coords'])
    for result in results:
        np.testing.assert_array_equal(result['coords'],coords)
    common=np.logical_and.reduce([r['coverage']>=coverage_fraction*r['coverage'].max() for r in results])
    east,north=np.meshgrid(coords,coords)
    field=(east>=east_limits[0])&(east<=east_limits[1])&(north>=north_limits[0])&(north<=north_limits[1])
    if not np.any(common&field):raise ValueError('No common covered pixels in display field.')
    peak=max(float(np.max(r['image'][common&field])) for r in results)
    if peak<=0:raise ValueError('No positive reconstructed intensity.')
    if scale=='log':
        norm=LogNorm(vmin=log_vmin_fraction*peak,vmax=peak)
    elif scale=='asinh':
        norm=AsinhNorm(linear_width=.01*peak,vmin=0,vmax=peak)
    else:
        norm=Normalize(vmin=0,vmax=peak)
    stretch=dict(kind=scale,vmin=float(norm.vmin),vmax=peak)
    if scale=='asinh':stretch['linear_width']=.01*peak
    if scale=='log':stretch['log_vmin_fraction']=log_vmin_fraction
    step=float(coords[1]-coords[0]);extent=[coords[0]-step/2,coords[-1]+step/2]*2
    with style():
        fig,axes=plt.subplots(1,len(results),figsize=(10,4.7),sharex=True,sharey=True,
                              constrained_layout=True,squeeze=False)
        axes=axes[0]
        for ax,result,label in zip(axes,results,titles):
            values=np.maximum(result['image'],norm.vmin) if scale=='log' else result['image']
            mesh=ax.imshow(np.ma.masked_where(~common,values),origin='lower',extent=extent,
                           cmap=cmap,norm=norm,interpolation='nearest')
            ax.set(title=label,xlabel='East offset [arcsec]',xlim=east_limits[::-1],ylim=north_limits,aspect='equal')
            ax.set_xticks([-1,0,1,2]);ax.set_yticks([-1,0,1,2])
        axes[0].set_ylabel('North offset [arcsec]')
        bar=fig.colorbar(mesh,ax=axes,shrink=.85,label=r'Nominal electrons s$^{-1}$ per image pixel')
        if scale=='asinh':
            powers=np.arange(np.ceil(np.log10(.01*peak)),np.floor(np.log10(peak))+1)
            bar.set_ticks(np.r_[0.,10.**powers])
        elif scale=='log':
            powers=np.arange(np.ceil(np.log10(norm.vmin)),np.floor(np.log10(peak))+1)
            if len(powers):bar.set_ticks(10.**powers)
        if title:fig.suptitle(title,fontsize=18)
    return fig,axes,dict(common_support=True,coverage_fraction=coverage_fraction,
        shared_flux_scale=True,flux_rescaling=False,cmap=cmap,
        stretch=stretch,
        east_limits_arcsec=list(east_limits),north_limits_arcsec=list(north_limits))


def plot_native_scan_residuals(records, results, labels, *, rank_pair=(1,0), n_windows=6):
    """Inspect measured profiles and model predictions in informative windows.

    Rank by excess squared error of rank_pair[0] over rank_pair[1]. Observations
    and background must match exactly. Curves show background-subtracted counts.
    """
    if len(results)!=len(labels) or len(results)<2:raise ValueError('Provide labelled results.')
    raw=np.asarray(results[0]['observed']);bg=np.asarray(results[0]['background'])
    for r in results:
        np.testing.assert_array_equal(r['observed'],raw)
        np.testing.assert_array_equal(r['background'],bg)
    slices=[];scores=[];offset=0
    for p in records:
        count=int(p['keep'].sum());sl=slice(offset,offset+count);slices.append(sl);offset+=count
        scores.append(float(np.sum((results[rank_pair[0]]['predicted'][sl]-raw[sl])**2)-
                            np.sum((results[rank_pair[1]]['predicted'][sl]-raw[sl])**2)))
    if offset!=len(raw):raise ValueError('Record/sample lengths differ.')
    chosen=np.argsort(scores)[-min(n_windows,len(records)):][::-1]
    with style():
        fig,axes=plt.subplots(int(np.ceil(len(chosen)/3)),3,figsize=(13,7),layout='constrained',squeeze=False)
        for ax,index in zip(axes.ravel(),chosen):
            p=records[index];sl=slices[index];j=np.flatnonzero(p['keep']);x=p['w0']+j*p['dw']
            ax.plot(x,raw[sl]-bg[sl],'ko',ms=3,label='Observed minus background')
            for r,label in zip(results,labels):ax.plot(x,r['predicted'][sl]-bg[sl],label=label)
            ax.set(xlabel='Native AL position [arcsec]',ylabel='Electrons',
                   title=f'FoV {p["fov"]}, AF{p["af"]}, window {index}')
        for ax in axes.ravel()[len(chosen):]:ax.set_visible(False)
        axes.ravel()[0].legend(fontsize=8)
        fig.suptitle('Forward-model check against individual scan profiles',fontsize=17)
    return fig,axes


def plot_individual_reconstructions(results, labels, *, east_limits=(-1.5,2.5),
                                    north_limits=(-1.5,2.5), coverage_fraction=.1,
                                    cmap='magma', scale='log', log_vmin_fraction=1.e-3,
                                    title=None, columns=2):
    """One independently normalized colorbar and coverage mask per reconstruction."""
    from matplotlib.colors import LogNorm, AsinhNorm, Normalize
    if not results or len(results)!=len(labels):raise ValueError('Provide matching results and labels.')
    if scale not in ('log','asinh','linear'):raise ValueError('Invalid colour scale.')
    if scale=='log' and not 0<log_vmin_fraction<1:raise ValueError('Invalid logarithmic display floor.')
    columns=min(columns,len(results));rows=int(np.ceil(len(results)/columns));settings=[]
    with style():
        fig,axes=plt.subplots(rows,columns,figsize=(6.5*columns,5.2*rows),layout='constrained',squeeze=False)
        for ax,result,label in zip(axes.ravel(),results,labels):
            coords=np.asarray(result['coords']);image=np.asarray(result['image']);coverage=np.asarray(result['coverage'])
            if coverage.max()<=0:raise ValueError('No positive coverage.')
            support=coverage>=coverage_fraction*coverage.max()
            e,n=np.meshgrid(coords,coords)
            field=(e>=east_limits[0])&(e<=east_limits[1])&(n>=north_limits[0])&(n<=north_limits[1])
            if not np.any(support&field):raise ValueError('No covered pixels in display region.')
            peak=float(np.max(image[support&field]))
            if peak<=0:raise ValueError('No positive intensity in display region.')
            if scale=='log':norm=LogNorm(vmin=log_vmin_fraction*peak,vmax=peak)
            elif scale=='asinh':norm=AsinhNorm(linear_width=.01*peak,vmin=0,vmax=peak)
            else:norm=Normalize(vmin=0,vmax=peak)
            values=np.maximum(image,norm.vmin) if scale=='log' else image
            step=float(coords[1]-coords[0]);extent=[coords[0]-step/2,coords[-1]+step/2]*2
            mesh=ax.imshow(np.ma.masked_where(~support,values),origin='lower',extent=extent,
                           cmap=cmap,norm=norm,interpolation='nearest')
            ax.set(title=label,xlabel='East offset [arcsec]',ylabel='North offset [arcsec]',
                   xlim=east_limits[::-1],ylim=north_limits,aspect='equal')
            ax.set_xticks([-1,0,1,2]);ax.set_yticks([-1,0,1,2])
            bar=fig.colorbar(mesh,ax=ax,shrink=.85,label=r'Nominal electrons s$^{-1}$ per image pixel')
            if scale=='log':
                powers=np.arange(np.ceil(np.log10(norm.vmin)),np.floor(np.log10(peak))+1)
                if len(powers):bar.set_ticks(10.**powers)
            elif scale=='asinh':
                powers=np.arange(np.ceil(np.log10(.01*peak)),np.floor(np.log10(peak))+1)
                bar.set_ticks(np.r_[0.,10.**powers])
            settings.append(dict(label=label,scale=scale,vmin=float(norm.vmin),vmax=peak,
                                 coverage_fraction=coverage_fraction))
        for ax in axes.ravel()[len(results):]:ax.set_visible(False)
        if title:fig.suptitle(title,fontsize=18)
    return fig,axes,dict(independent_colour_scales=True,panels=settings,cmap=cmap,
        east_limits_arcsec=list(east_limits),north_limits_arcsec=list(north_limits))
