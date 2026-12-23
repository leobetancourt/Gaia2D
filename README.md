# Gaia2D

Reconstruct 2D images of the sky from Gaia's 1D scans, using real Gaia DR4 epoch
images or simulated transits.

## Quick-start

Install with:

```bash
cd gaia2d
pip install -e .
```

Simulate a binary and reconstruct it (no download needed):

```bash
gaia2d run configs/Binary.py --separation 0.25 --delta-g 2
```

Reconstruct a real source from its **Gaia DR4** source ID, here jointly with every
DR4 source within 2 arcsec:

```bash
gaia2d reconstruct 2202703050388170880 --radius 2
```

Downloads are cached in `~/.cache/gaia2d` and reused. Pass `--login` if the archive
asks for authentication.

## Configs

A config is a dataclass that subclasses `Target` (real data) or `Simulation`:

```python
from dataclasses import dataclass
from gaia2d import Target

@dataclass(frozen=True)
class MyQuasar(Target):
    source_id: int = 2202703050388170880
    radius: float = 2.0
    iterations: int = 300
```

Command line arguments are parsed from the config's fields, including any you add,
so `gaia2d run MyQuasar.py --iterations 500 --fov 4` works. List them with
`gaia2d run MyQuasar.py --help`. A `Simulation` also defines `sources()` and
`scan_angles()`; see `configs/Binary.py`.

| Setting | Meaning | Default |
| --- | --- | --- |
| `fov` | Field width [arcsec] | 6 or more (`Target`), 1 (`Simulation`) |
| `pixel_size` | [arcsec] | 0.02 (`Target`), 0.025 (`Simulation`) |
| `method` | `rl`; simulations also take `admm_tv`, `fbp`, `faststack` | `rl` |
| `iterations` | For `rl` and `admm_tv` | 200 |
| `smooth_sigma` | Smoothing per RL iteration [pixels]; 0 turns it off | 0.75 |

## Output

`gaia2d run` saves to `output/<config>/<settings hash>/`, and `gaia2d reconstruct` to
the cache; `--output-dir` overrides both. Each run writes `reconstruction.npz`,
`.fits` and `.png`, plus `settings.json`. Replot with:

```bash
gaia2d plot OUTPUT_DIR --stretch log --crop 2
```

Images show relative morphology, not calibrated photometry. Real data are fitted with
a mean 2D PSF digitized from Rowell et al. (2021), not Gaia's own PSF calibration.

## Layout

| Location | Contents |
| --- | --- |
| `configs/` | Example configuration scripts |
| `gaia2d/cli.py`, `run.py` | Command line; loading and running configs |
| `gaia2d/detail/config.py` | `Target` and `Simulation` base classes |
| `gaia2d/instrument/` | Epoch images, PSF, noise and transit simulation |
| `gaia2d/recon/` | Solvers: `rl.py` (RL and ADMM-TV), `fbp.py`, `faststack.py` |
| `gaia2d/tools/` | Archive access, saving and plotting |
| `gaia2d/common/helpers.py` | Constants, coordinates, photometry |

Everything is usable from Python too, e.g. `from gaia2d.recon import rl`.

## Notes

Run the tests with `pytest tests`. `gaia2d.gaia_scan_angles` needs
[gaiamock](https://github.com/kareemelbadry/gaiamock): clone it and set `GAIAMOCK_DIR`.
See [docs/admm_tv.md](docs/admm_tv.md) for the ADMM-TV solver and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for software and data credits.
