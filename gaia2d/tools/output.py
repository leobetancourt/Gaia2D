"""Save reconstructions as NPZ, FITS and a PNG preview."""
from pathlib import Path

import numpy as np
from astropy.io import fits


def preview(image, fov, *, title='', stretch='asinh', cmap='inferno', crop=None):
    """Figure of a reconstruction, east to the right as in the rest of Gaia2D."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import AsinhNorm, LogNorm, Normalize
    from matplotlib.figure import Figure

    peak = float(np.nanmax(image))
    norm = dict(asinh=lambda: AsinhNorm(linear_width=max(peak*.03, 1e-12)),
                log=lambda: LogNorm(vmin=peak*1e-3, vmax=peak, clip=True),
                linear=lambda: Normalize(vmin=0, vmax=peak))[stretch]()
    fig = Figure(figsize=(6, 5), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.imshow(image, origin='lower', extent=[-fov/2, fov/2]*2, cmap=cmap, norm=norm)
    if crop:
        ax.set(xlim=(-crop/2, crop/2), ylim=(-crop/2, crop/2))
    ax.set(xlabel='East offset [arcsec]', ylabel='North offset [arcsec]', title=title)
    return fig


def save(result, output, *, title, fov, pixel_size, method, header=None):
    """Write reconstruction.{npz,fits,png} to ``output``."""
    output = Path(output)
    image = np.asarray(result['image'])
    np.savez_compressed(output/'reconstruction.npz', **{**result, 'fov': fov, 'title': title})
    cards = fits.Header()
    cards['METHOD'] = method
    cards['PIXSCALE'] = pixel_size
    cards['FOV'] = fov
    cards['CTYPE1'], cards['CTYPE2'] = 'EAST', 'NORTH'
    cards['CUNIT1'] = cards['CUNIT2'] = 'arcsec'
    cards['CRPIX1'] = cards['CRPIX2'] = (image.shape[0]+1)/2
    cards['CRVAL1'] = cards['CRVAL2'] = 0.
    cards['CDELT1'] = cards['CDELT2'] = pixel_size
    history = dict(header or {})
    note = history.pop('HISTORY', None)
    cards.update(history)
    if note:
        cards['HISTORY'] = note
    hdus = [fits.PrimaryHDU(image, cards)]
    if 'coverage' in result:
        hdus.append(fits.ImageHDU(result['coverage'], name='COVERAGE'))
    fits.HDUList(hdus).writeto(output/'reconstruction.fits', overwrite=True)
    preview(image, fov, title=title).savefig(output/'reconstruction.png', dpi=160)
