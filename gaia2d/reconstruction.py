"""The object reconstruct() returns, and notebook plotting of one or several reconstructions."""
import json
import shutil
from pathlib import Path

import numpy as np

PLOT_EXTENT = .7        # plots reach this far from the centre, short of the bright edge artefacts [arcsec]

# inside $\rm ...$ a hyphen would print as a minus sign, so it stays outside the math
METHOD_LABELS = {'rl': r'$\rm RL', 'os_em': r'$\rm OS$-$\rm EM', 'admm_tv': r'$\rm ADMM$-$\rm TV',
                 'fbp': r'$\rm FBP', 'faststack': r'$\rm Faststack'}
PSF_LABELS = {'empirical': r'{,}\ empirical\ LSF', 'mean2d': r'{,}\ mean\ 2D\ PSF'}


class Reconstruction:
    """A reconstructed image with its settings.

    image         2D array, row 0 at the south, east increasing with column index
                  (plots flip the x axis so east is to the left)
    fov           field width [arcsec]; the target is at the centre
    pixel_size    [arcsec]
    settings      every option used (also in output_dir/settings.json)
    result        everything the solver returned (coverage, iterations, ...)
    output_dir    folder with reconstruction.{npz,fits,png,pdf}
    g_mag         the target's Gaia G magnitude (chooses the null stars for find_candidates)

    rec.plot() draws it; evaluating ``rec`` in a notebook cell shows it.
    rec.find_candidates() lists candidate companions with their significance.
    """

    def __init__(self, result, settings, output_dir=None, title=None, plot_extent=None, g_mag=None):
        self.result = result
        self.settings = settings
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.image = np.asarray(result['image'])
        self.fov = float(settings['fov_arcsec'])
        self.pixel_size = float(settings['pixel_size_arcsec'])
        self.source_id = int(settings['source_id'])
        self.method = settings['method']
        self.psf = settings['psf']
        self.radius = settings.get('radius_arcsec')
        self.primary_peak = float(result.get('primary_peak', 1.))
        self.coverage = result.get('coverage')
        self.g_mag = None if g_mag is None or not np.isfinite(g_mag) else float(g_mag)
        self.title = str(self.source_id) if title is None else title
        self.plot_extent = (self.radius or 0.)+PLOT_EXTENT if plot_extent is None else float(plot_extent)

    @property
    def label(self):
        """Short method name for legends and panel titles, e.g. 'RL, empirical LSF'."""
        return METHOD_LABELS.get(self.method, r'$\rm '+self.method.replace('_', r'\_'))+PSF_LABELS.get(self.psf, '')+'$'

    @property
    def offsets(self):
        """Pixel-centre east and north offsets from the target [arcsec], each of length image.shape[0]."""
        side = len(self.image)
        centres = (np.arange(side)+.5)*self.fov/side-self.fov/2
        return centres, centres

    def plot(self, ax=None, **kwargs):
        """Draw the image; returns the axes. Keywords as in gaia2d.plot."""
        return plot(self, ax=ax, **kwargs)

    def find_candidates(self, **kwargs):
        """Candidate point sources with Student-t and null-star significances; see gaia2d.find_candidates."""
        from .detection import find_candidates
        return find_candidates(self, **kwargs)

    def __repr__(self):
        where = f', output_dir={str(self.output_dir)!r}' if self.output_dir else ''
        return (f'Reconstruction(source_id={self.source_id}, method={self.method!r}, psf={self.psf!r}, '
                f'shape={self.image.shape}, fov={self.fov:g} arcsec{where})')

    def _repr_png_(self):
        import io
        ax = self.plot()
        buffer = io.BytesIO()
        ax.figure.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        _close(ax.figure)
        return buffer.getvalue()

    def __iter__(self):
        """Older code unpacks ``result, output_dir = gaia2d.reconstruct(...)``; keep that working."""
        return iter((self.result, self.output_dir))


def _mark(ax, candidates, colour='#75fbfd'):
    """Circle candidates: solid above the null-star threshold, dotted if only sigma_t >= 3."""
    from matplotlib.patches import Circle
    radius = candidates.meta.get('aperture_diameter', .1)/2
    e0, n0 = candidates.meta.get('primary_east', 0.), candidates.meta.get('primary_north', 0.)
    for row in candidates:
        strong = bool(row['detected'])
        if not strong and not row['sigma_t'] >= 3:
            continue
        ax.add_patch(Circle((row['east']+e0, row['north']+n0), radius, fill=False, lw=1.,
                            ec=colour, ls='-' if strong else ':'))


def load(path):
    """Read a saved reconstruction: its output folder or the reconstruction.npz inside it."""
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    npz = folder/'reconstruction.npz' if path.is_dir() else path
    with np.load(npz) as saved:
        result = {k: saved[k] for k in saved.files if k not in ('fov', 'title', 'plot_extent')}
        title, extent = str(saved['title']), float(saved['plot_extent'])
    for key, value in result.items():
        if value.ndim == 0:
            result[key] = value.item()
    settings = json.loads((folder/'settings.json').read_text())
    g_mag = None
    if (folder/'sources.ecsv').exists():
        from astropy.table import Table
        sources = Table.read(folder/'sources.ecsv', format='ascii.ecsv')
        row = sources[np.asarray(sources['source_id']) == settings['source_id']]
        if len(row) and 'phot_g_mean_mag' in row.colnames:
            g_mag = float(np.ma.filled(np.ma.asarray(row['phot_g_mean_mag'][0], float), np.nan))
    return Reconstruction(result, settings, folder, title=title, plot_extent=extent, g_mag=g_mag)


def _close(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)


def _style():
    """Project style for figures this module creates; rcParams outside are untouched."""
    import matplotlib
    tex = bool(shutil.which('latex') and shutil.which('dvipng'))
    params = {'text.usetex': tex, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.linewidth': 1.2,
              'axes.formatter.use_mathtext': True}
    if not tex:
        params['font.serif'] = ['cmr10', 'CMU Serif', 'DejaVu Serif']
    return matplotlib.rc_context(params)


def draw(ax, image, fov, *, stretch='log', cmap='cubehelix', extent=PLOT_EXTENT, decades=3, normalize=True):
    """Draw an image on true east/north offsets with east to the left; returns the QuadMesh.

    The image is scaled to the primary's peak (brightest pixel within 0.2 arcsec of the centre) unless
    normalize=False. stretch: 'log' (``decades`` below the peak), 'asinh' or 'linear'.
    """
    from matplotlib.colors import AsinhNorm, LogNorm, Normalize
    from matplotlib.ticker import MaxNLocator
    from .tools.output import primary_peak

    image = np.asarray(image, float)
    if normalize:
        try:
            image = image/primary_peak(image, fov)
        except ValueError:      # nothing at the centre: scale to the brightest pixel
            image = image/np.max(image)
    if stretch == 'log':
        floor = 10.**-decades
        image, norm = np.maximum(image, floor), LogNorm(vmin=floor, vmax=1)
    elif stretch == 'asinh':
        norm = AsinhNorm(linear_width=.03, vmin=0, vmax=1)
    elif stretch == 'linear':
        norm = Normalize(vmin=0, vmax=1)
    else:
        raise ValueError("stretch must be 'log', 'asinh' or 'linear'.")
    half = min(extent, fov/2)
    edges = np.linspace(-fov/2, fov/2, len(image)+1)
    mesh = ax.pcolormesh(edges, edges, image, norm=norm, cmap=cmap, rasterized=True)
    ax.set(xlim=(half, -half), ylim=(-half, half), aspect='equal')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(direction='in', top=True, right=True, labelsize=12)
    return mesh


def plot(reconstructions, ax=None, *, titles=None, extent=None, stretch='log', cmap='cubehelix', decades=3,
         colorbar=False, panel_size=4., candidates=None, save=None):
    """Plot one reconstruction, or several side by side with the same field of view.

    reconstructions  a Reconstruction, a saved output folder or .npz path, or a list of these
    ax               axes to draw into (one per reconstruction); default: a new figure
    titles           panel titles; default the source ID for one image, the method for several
    extent           half-width shown [arcsec]; default 0.7 (plus the radius of a joint fit),
                     short of the bright artefacts at the coverage edge
    stretch          'log' (``decades`` below each panel's primary peak), 'asinh' or 'linear'
    colorbar         add a colour bar (relative to the primary's peak)
    candidates       a table from find_candidates (or a list, one per panel): circles of the aperture
                     size, solid for candidates above the null-star threshold, dotted for the others
                     with sigma_t >= 3; candidates below both are not drawn
    save             path; writes .png (dpi 200) and .pdf with that name
    Returns the axes (an array of axes for a list).
    """
    import matplotlib.pyplot as plt

    single = not isinstance(reconstructions, (list, tuple))
    recs = [r if isinstance(r, Reconstruction) else load(r) for r in ([reconstructions] if single else reconstructions)]
    if titles is None:
        titles = [r.title for r in recs] if single else [r.label for r in recs]
    elif isinstance(titles, str):
        titles = [titles]
    if len(titles) != len(recs):
        raise ValueError('Give one title per reconstruction.')
    extent = max(r.plot_extent for r in recs) if extent is None else extent

    with _style():
        if ax is None:
            fig, axes = plt.subplots(1, len(recs), figsize=(panel_size*len(recs)+(.6 if colorbar else 0), panel_size),
                                     sharey=True, squeeze=False, gridspec_kw=dict(wspace=.05))
            axes = axes[0]
        else:
            axes = np.atleast_1d(ax)
            fig = axes[0].figure
            if len(axes) != len(recs):
                raise ValueError('Give one axes per reconstruction.')
        for i, (rec, a, title) in enumerate(zip(recs, axes, titles)):
            mesh = draw(a, rec.image, rec.fov, stretch=stretch, cmap=cmap, extent=extent, decades=decades)
            a.set_xlabel(r'$\rm east\ offset\ [arcsec]$', fontsize=15)
            if i == 0 or ax is not None:
                a.set_ylabel(r'$\rm north\ offset\ [arcsec]$', fontsize=15)
            a.set_title(title, fontsize=18 if single else 15)
            found = candidates[i] if isinstance(candidates, (list, tuple)) else candidates if i == 0 else None
            if found is not None:
                _mark(a, found)
        if colorbar:
            bar = fig.colorbar(mesh, ax=list(axes), fraction=.046/len(recs)**.5, pad=.02)
            bar.set_label(r'$\rm flux\ /\ primary\ peak$', fontsize=13)
            bar.ax.tick_params(direction='in', labelsize=11)
        if save is not None:
            save = Path(save)
            fig.savefig(save.with_suffix('.png'), dpi=200, bbox_inches='tight')
            fig.savefig(save.with_suffix('.pdf'), bbox_inches='tight')
    return axes[0] if single else axes
