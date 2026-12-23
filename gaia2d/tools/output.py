"""Normalize, save and plot reconstructions."""
from pathlib import Path
import shutil

import numpy as np
from astropy.io import fits

PRIMARY_RADIUS = .2     # the primary is the brightest pixel this close to the image centre [arcsec]
PLOT_EXTENT = .7        # plots reach this far from the centre, short of the bright edge artefacts [arcsec]


def primary_peak(image, fov):
    """Brightest pixel value within PRIMARY_RADIUS of the image centre (the target)."""
    side = len(image)
    coords = (np.arange(side)+.5)*fov/side-fov/2
    east, north = np.meshgrid(coords, coords)
    near = np.hypot(east, north) <= max(PRIMARY_RADIUS, fov/side)
    peak = float(np.max(image[near]))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f'No positive flux within {PRIMARY_RADIUS} arcsec of the target to normalize by; '
                         'use --no-normalize.')
    return peak


def plot_image(image, fov, path, *, title='', stretch='log', cmap='cubehelix', extent=PLOT_EXTENT, dpi=200):
    """Save a reconstruction, scaled to the primary's peak, as PNG and PDF.

    extent is the half-width shown [arcsec]. North is up and east is to the left.
    """
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import AsinhNorm, LogNorm, Normalize
    from matplotlib.figure import Figure

    try:
        image = image/primary_peak(image, fov)
    except ValueError:      # nothing at the centre: scale to the brightest pixel
        image = image/np.max(image)
    if stretch == 'log':
        image, norm = np.maximum(image, 1e-3), LogNorm(vmin=1e-3, vmax=1)
    else:
        norm = AsinhNorm(linear_width=.03, vmin=0, vmax=1) if stretch == 'asinh' else Normalize(vmin=0, vmax=1)
    half = min(extent, fov/2)
    edges = np.linspace(-fov/2, fov/2, len(image)+1)
    tex = bool(shutil.which('latex') and shutil.which('dvipng'))
    style = {'text.usetex': tex, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.linewidth': 1.2}
    with matplotlib.rc_context(style):
        fig = Figure(figsize=(5.5, 5.5))
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.pcolormesh(edges, edges, image, norm=norm, cmap=cmap, rasterized=True)
        ax.set(xlim=(half, -half), ylim=(-half, half), aspect='equal')
        ax.set_xlabel(r'$\rm east\ offset\ [arcsec]$', fontsize=15)
        ax.set_ylabel(r'$\rm north\ offset\ [arcsec]$', fontsize=15)
        ax.set_title(title, fontsize=18)
        ax.tick_params(direction='in', top=True, right=True, labelsize=12)
        path = Path(path)
        fig.savefig(path.with_suffix('.png'), dpi=dpi, bbox_inches='tight')
        fig.savefig(path.with_suffix('.pdf'), dpi=dpi, bbox_inches='tight')


def save(result, output, *, title, fov, pixel_size, method, header=None, extent=PLOT_EXTENT):
    """Write reconstruction.{npz,fits,png,pdf} to ``output``."""
    output = Path(output)
    image = np.asarray(result['image'])
    np.savez_compressed(output/'reconstruction.npz', fov=fov, title=title, plot_extent=extent,
                        **{k: v for k, v in result.items() if v is not None})
    cards = fits.Header()
    cards['METHOD'] = method
    cards['PIXSCALE'] = pixel_size
    cards['FOV'] = fov
    cards['CTYPE1'], cards['CTYPE2'] = 'EAST', 'NORTH'
    cards['CUNIT1'] = cards['CUNIT2'] = 'arcsec'
    cards['CRPIX1'] = cards['CRPIX2'] = (image.shape[0]+1)/2
    cards['CRVAL1'] = cards['CRVAL2'] = 0.
    cards['CDELT1'] = cards['CDELT2'] = pixel_size
    cards.update(header or {})
    hdus = [fits.PrimaryHDU(image, cards)]
    if 'coverage' in result:
        hdus.append(fits.ImageHDU(result['coverage'], name='COVERAGE'))
    fits.HDUList(hdus).writeto(output/'reconstruction.fits', overwrite=True)
    plot_image(image, fov, output/'reconstruction', title=title, extent=extent)
