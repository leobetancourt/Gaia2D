"""Load and run configuration scripts."""
import importlib.util
import inspect
from pathlib import Path

from .detail import Reconstruction, Simulation, Target


def load_config(config_file):
    """Return the config class defined in a Python file."""
    path = Path(config_file).resolve()
    spec = importlib.util.spec_from_file_location(f'gaia2d_config_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    found = [obj for obj in vars(module).values() if inspect.isclass(obj)
             and issubclass(obj, Reconstruction) and obj.__module__ == module.__name__]
    if len(found) != 1:
        raise ValueError(f'{path.name} must define exactly one Target or Simulation class; found {len(found)}.')
    return found[0]


def run(config, output_dir=None, *, default_parent=None, **archive_options):
    """Run a config instance. ``archive_options`` go to ``gaia2d.tools.archive.Archive``."""
    from .recon.main import run_simulation, run_target
    from .tools.archive import Archive

    if isinstance(config, Target):
        result, output = run_target(config, Archive(**archive_options), output_dir, default_parent)
    elif isinstance(config, Simulation):
        result, output = run_simulation(config, output_dir, default_parent)
    else:
        raise TypeError('config must be a Target or Simulation.')
    print(f'Saved reconstruction: {output.resolve()}', flush=True)
    return result, output


def run_config(config_file, output_dir=None, *, archive_options=None, **settings):
    """Run a config file, overriding any of its settings."""
    config = load_config(config_file)(**settings)
    return run(config, output_dir, default_parent=Path('output')/Path(config_file).stem,
               **(archive_options or {}))
