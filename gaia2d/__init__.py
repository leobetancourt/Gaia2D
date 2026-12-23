"""Reconstruct 2D sky scenes from Gaia's 1D scans."""
from importlib import import_module

__version__ = '0.1.0'

from .detail import Reconstruction, Simulation, Target
from .run import load_config, run_config

# Loaded on first use, so `import gaia2d` and `gaia2d --help` stay fast.
_LAZY = {
    'make_sources': 'instrument.simulation',
    'simulate_scans': 'instrument.simulation',
    'gaia_scan_angles': 'instrument.simulation',
    'load_epoch_table': 'instrument.epoch_images',
    'prepare_native_windows': 'instrument.epoch_images',
    'MeanPSF2D': 'instrument.psf',
    'Richardson_Lucy': 'recon.rl',
    'ADMM_TV': 'recon.rl',
    'reconstruct_from_scans': 'recon.rl',
    'reconstruct_native_psf2d': 'recon.rl',
    'filtered_back_projection': 'recon.fbp',
    'faststack': 'recon.faststack',
}


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(f'{__name__}.{_LAZY[name]}'), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted([*globals(), *_LAZY])
