from pathlib import Path

import click

from . import __version__
from .run import _settings, reconstruct as run_reconstruct


@click.group()
@click.version_option(__version__, prog_name='gaia2d')
def cli():
    """Reconstruct 2D images of the sky from Gaia's 1D scans."""


def checked(function, *args, **kwargs):
    """Turn expected failures into a one-line message and a nonzero exit status."""
    try:
        return function(*args, **kwargs)
    except KeyboardInterrupt:
        raise click.ClickException('Interrupted; completed downloads remain cached.') from None
    except Exception as exc:
        raise click.ClickException(f'{type(exc).__name__}: {exc}') from exc


FOLDER = click.Path(file_okay=False, path_type=Path)


@cli.command()
@click.argument('source_id', type=int)
@click.option('--method', type=click.Choice(['rl', 'admm_tv', 'fbp', 'faststack'], case_sensitive=False),
              default='rl', show_default=True)
@click.option('--psf', type=click.Choice(['empirical', 'mean2d', 'none'], case_sensitive=False),
              default='none', show_default=True,
              help='none: top-hat response, no deconvolution. empirical: per-window DR4 LSF, rl and admm_tv. '
                   'mean2d: Rowell et al. (2021) mean 2D PSF, rl only.')
@click.option('--radius', type=float, help='Joint fit of all DR4 sources within this radius [arcsec].')
@click.option('--smooth-sigma', type=float,
              help='Smoothing per RL iteration [pixels]; 0 turns it off. Default: 0.75, or 0 with a PSF.')
@click.option('--iterations', type=int, default=200, show_default=True)
@click.option('--fov', type=float, help='Field width [arcsec]. Default: 3, or more for a joint fit.')
@click.option('--pixel-size', type=float, default=.02, show_default=True, help='[arcsec]')
@click.option('--tv-weight', type=float, default=.01, show_default=True, help='Regularization, admm_tv only.')
@click.option('--motion', type=click.Choice(['fit', 'gaia', 'none']),
              help='Source motion to remove: fitted, from the catalogue, or none (galaxies, quasars). '
                   'Default: fit, or gaia for a joint fit.')
@click.option('--nu-eff', type=float, help='Source colour for the LSF [1/um]. Default: from Gaia.')
@click.option('--normalize/--no-normalize', default=True, show_default=True,
              help="Divide the image by the primary's peak.")
@click.option('--stack/--no-stack', default=True, show_default=True,
              help='Sum the CCDs of each transit (faster) or fit each one.')
@click.option('--min-ccds', type=int, default=5, show_default=True,
              help='With the empirical LSF, only solve for pixels covered by this many CCDs.')
@click.option('--output-dir', type=FOLDER, help='Default: a directory specific to these settings, in the cache.')
@click.option('--cache-dir', type=FOLDER, help='Default: ~/.cache/gaia2d')
@click.option('--refresh', is_flag=True, help='Query and download again.')
@click.option('--login', is_flag=True, help='Prompt for Gaia Archive credentials.')
@click.option('--credentials-file', type=click.Path(exists=True, dir_okay=False, path_type=Path))
def reconstruct(source_id, output_dir, cache_dir, refresh, login, credentials_file, **settings):
    """Reconstruct a source from its Gaia DR4 source ID."""
    try:
        _settings(source_id, **settings)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    checked(run_reconstruct, source_id, **settings, output_dir=output_dir, cache_dir=cache_dir,
            refresh=refresh, login=login, credentials_file=credentials_file)


@cli.command()
@click.argument('path', type=click.Path(exists=True, path_type=Path))
@click.option('--stretch', type=click.Choice(['log', 'asinh', 'linear']), default='log', show_default=True)
@click.option('--cmap', default='cubehelix', show_default=True)
@click.option('--extent', type=click.FloatRange(min=0, min_open=True),
              help='Distance from the centre to show [arcsec]. Default: 0.7, plus the radius of a joint fit.')
@click.option('--title')
@click.option('--dpi', type=int, default=200, show_default=True)
@click.option('-o', '--output', type=click.Path(dir_okay=False, path_type=Path),
              help='Saved as both .png and .pdf. Default: plot.png beside the reconstruction.')
def plot(path, stretch, cmap, extent, title, dpi, output):
    """Plot a saved reconstruction (an output directory or its .npz file)."""
    import numpy as np
    from .tools.output import plot_image

    path = path/'reconstruction.npz' if path.is_dir() else path
    output = output or path.with_name('plot.png')

    def draw():
        with np.load(path) as saved:
            plot_image(saved['image'], float(saved['fov']), output, stretch=stretch, cmap=cmap, dpi=dpi,
                       extent=float(saved['plot_extent']) if extent is None else extent,
                       title=str(saved['title']) if title is None else title)
    checked(draw)
    click.echo(f'Saved plot: {output.with_suffix(".png").resolve()} (and .pdf)')


if __name__ == '__main__':
    cli()
