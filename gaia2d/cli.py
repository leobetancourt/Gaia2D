from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Union, get_args, get_origin, get_type_hints

import click

from . import __version__
from .detail import Target
from .run import load_config, run as run_reconstruction, run_config


@click.group()
@click.version_option(__version__, prog_name='gaia2d')
def cli():
    """Reconstruct 2D sky scenes from Gaia's 1D scans."""


def archive_options(command):
    """Options shared by commands that may read real Gaia data."""
    for option in reversed([
        click.option('--output-dir', type=click.Path(file_okay=False, path_type=Path),
                     help='Where to save. Default: a directory specific to these settings.'),
        click.option('--cache-dir', type=click.Path(file_okay=False, path_type=Path),
                     help='Catalogue and epoch-image cache. Default: ~/.cache/gaia2d'),
        click.option('--refresh', is_flag=True, help='Query and download again.'),
        click.option('--login', is_flag=True, help='Prompt for Gaia Archive credentials.'),
        click.option('--credentials-file', type=click.Path(exists=True, dir_okay=False, path_type=Path)),
    ]):
        command = option(command)
    return command


def checked(function, *args, **kwargs):
    """Turn expected failures into a one-line message and a nonzero exit status."""
    try:
        return function(*args, **kwargs)
    except KeyboardInterrupt:
        raise click.ClickException('Interrupted; completed downloads remain cached.') from None
    except Exception as exc:
        raise click.ClickException(f'{type(exc).__name__}: {exc}') from exc


def make_config(config_class, **settings):
    try:
        return config_class(**settings)
    except (TypeError, ValueError) as exc:
        raise click.UsageError(str(exc)) from exc


def config_options(config_class):
    """One command-line option per config field, typed from its annotation."""
    hints = get_type_hints(config_class)
    options = []
    for field in fields(config_class):
        kind = hints[field.name]
        if get_origin(kind) is Union:       # Optional[X] -> X
            kind = next(k for k in get_args(kind) if k is not type(None))
        if kind not in (int, float, str, bool):
            continue                        # only simple settings can be typed on a command line
        name = field.name.replace('_', '-')
        default = None if field.default is MISSING else field.default
        flag = f'--{name}/--no-{name}' if kind is bool else f'--{name}'
        if field.name == 'method':
            kind = click.Choice(config_class.METHODS, case_sensitive=False)
        options.append(click.Option([field.name, flag], type=kind, default=default,
                                    show_default=default is not None))
    return options


class ConfigCommand(click.Command):
    """Command whose options come from the config file named in its arguments."""

    def parse_args(self, ctx, args):
        if not hasattr(self, 'static_params'):
            self.static_params = list(self.params)
        self.params = list(self.static_params)
        config_file = next((a for a in args if a.endswith('.py') and Path(a).is_file()), None)
        if config_file:
            options = config_options(checked(load_config, config_file))
            clash = {p.name for p in self.params} & {o.name for o in options}
            if clash:
                raise click.UsageError(f'Config fields reuse reserved option names: {", ".join(sorted(clash))}')
            self.params += options
        return super().parse_args(ctx, args)


@cli.command(cls=ConfigCommand)
@click.argument('config_file', type=click.Path(exists=True, dir_okay=False))
@archive_options
def run(config_file, output_dir, cache_dir, refresh, login, credentials_file, **settings):
    """Run a configuration script.

    Every setting in the config is also an option; list them with
    `gaia2d run CONFIG_FILE --help`.
    """
    make_config(load_config(config_file), **settings)       # report bad settings as usage errors
    checked(run_config, config_file, output_dir, archive_options=dict(cache_dir=cache_dir,
            refresh=refresh, login=login, credentials_file=credentials_file), **settings)


@dataclass(frozen=True)
class Source(Target):
    """Target given entirely on the command line."""


@cli.command()
@click.argument('source_id', type=int)
@click.option('--radius', type=float, help='Jointly fit all DR4 sources within this radius [arcsec].')
@click.option('--method', type=click.Choice(Source.METHODS, case_sensitive=False),
              default=Source.method, show_default=True)
@click.option('--fov', type=float, help='Field width [arcsec]. Default: at least 6, larger for a cone.')
@click.option('--pixel-size', type=float, default=Source.pixel_size, show_default=True, help='[arcsec]')
@click.option('--iterations', type=int, default=Source.iterations, show_default=True)
@click.option('--smooth-sigma', type=float, default=Source.smooth_sigma, show_default=True,
              help='Smoothing per iteration [pixels].')
@archive_options
def reconstruct(output_dir, cache_dir, refresh, login, credentials_file, **settings):
    """Reconstruct a Gaia DR4 source without writing a config."""
    config = make_config(Source, **settings)
    checked(run_reconstruction, config, output_dir, cache_dir=cache_dir, refresh=refresh,
            login=login, credentials_file=credentials_file)


@cli.command()
@click.argument('path', type=click.Path(exists=True, path_type=Path))
@click.option('--stretch', type=click.Choice(['asinh', 'log', 'linear']), default='asinh', show_default=True)
@click.option('--cmap', default='inferno', show_default=True)
@click.option('--crop', type=click.FloatRange(min=0, min_open=True), help='Show only the central width [arcsec].')
@click.option('--title')
@click.option('--dpi', type=int, default=300, show_default=True)
@click.option('-o', '--output', type=click.Path(dir_okay=False, path_type=Path),
              help='Default: plot.png beside the reconstruction.')
def plot(path, stretch, cmap, crop, title, dpi, output):
    """Plot a saved reconstruction (an output directory or its .npz file)."""
    import numpy as np
    from .tools.output import preview

    path = path/'reconstruction.npz' if path.is_dir() else path
    output = output or path.with_name('plot.png')

    def draw():
        with np.load(path) as saved:
            figure = preview(saved['image'], float(saved['fov']), stretch=stretch, cmap=cmap, crop=crop,
                             title=str(saved['title']) if title is None else title)
        figure.savefig(output, dpi=dpi)
    checked(draw)
    click.echo(f'Saved plot: {output.resolve()}')


if __name__ == '__main__':
    cli()
