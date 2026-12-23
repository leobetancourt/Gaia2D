# Gaia2D

Reconstruct 2D images of the sky from Gaia DR4 epoch images, which are mostly 1D scans
at many angles.

## Quick-start

```bash
cd gaia2d
pip install -e .
gaia2d reconstruct 2202703050388170880
```

Use a **Gaia DR4** source ID. The epoch images are downloaded once and cached in
`~/.cache/gaia2d`. Pass `--login` if the archive asks for authentication.

By default this runs Richardson-Lucy (RL) with a top-hat response: each sample is treated as
a box on the sky, so the image stays blurred by Gaia's PSF. The image is smoothed by 0.75
pixels per iteration.

## Options

```bash
gaia2d reconstruct ID --psf empirical           # deconvolve with the empirical DR4 LSF
gaia2d reconstruct ID --psf mean2d              # Rowell et al. (2021) mean 2D PSF
gaia2d reconstruct ID --smooth-sigma 0.5        # smooth each RL iteration [pixels]
gaia2d reconstruct ID --method faststack        # rl, admm_tv, fbp or faststack
gaia2d reconstruct ID --radius 2                # joint fit of all DR4 sources within 2 arcsec
gaia2d reconstruct ID --motion none             # galaxies and quasars
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--method` | `rl`, `admm_tv`, `fbp`, `faststack` | `rl` |
| `--psf` | `none` (top-hat response), `empirical` (`rl`, `admm_tv`), `mean2d` (`rl` only) | `none` |
| `--smooth-sigma` | Gaussian smoothing per RL iteration [pixels] | 0.75, or 0 with a PSF |
| `--radius` | Joint fit radius [arcsec]; not for `fbp` | one source |
| `--iterations` | For `rl` and `admm_tv` | 200 |
| `--fov`, `--pixel-size` | [arcsec] | 3 (wider for a joint fit), 0.02 |
| `--motion` | Source motion to remove: `fit`, `gaia` (catalogue), `none` | `fit`; `gaia` for a joint fit |
| `--stack/--no-stack` | Sum the CCDs of each transit, or fit each one | stack |
| `--min-ccds` | With the empirical LSF, solve only for pixels covered by this many CCDs | 5 |

`gaia2d reconstruct --help` lists the rest. From Python:

```python
import gaia2d
result, output_dir = gaia2d.reconstruct(2202703050388170880, radius=2, psf='empirical')
result['image']
```

## Output

Each run writes `reconstruction.npz`, `.fits`, `.png` and `.pdf`, with `settings.json` and tables
of the windows used and rejected. It prints the folder; choose one with `--output-dir`.

The image is divided by the primary's peak, the brightest pixel within 0.2 arcsec of the target.
The divisor is saved as `primary_peak` (`PRIMPEAK` in the FITS header); `--no-normalize` skips this.
Images show relative morphology, not calibrated photometry.

Bright artefacts are common at the edge of the area the windows cover, so plots only reach
0.7 arcsec from the target (plus the radius, for a joint fit). The saved image is the full field.
Plots have east to the left; in the saved arrays, east increases with column index. Replot with:

```bash
gaia2d plot OUTPUT_DIR --extent 1.5 --stretch asinh
```

## Empirical LSF

With `--psf empirical`, RL uses the line-spread function (LSF) of each CCD window. The tables in `gaia2d/instrument/dr4_lsf/` give the along-scan profile as a function of CCD,
field of view, position on the CCD, time, colour and magnitude. They were fitted to ungated
1D windows at G = 13-19. Brighter stars, whose 2D windows are summed to 1D, and gated windows use the
nearest 1D profile. In a joint fit, each window uses the LSF of the source it was assigned to.

## Layout

| Location | Contents |
| --- | --- |
| `gaia2d/cli.py`, `run.py` | Command line; settings, download and saving |
| `gaia2d/instrument/` | Epoch images, empirical LSF, Rowell et al. PSF |
| `gaia2d/recon/` | `main.py` (joint fits, solver choice), `rl.py` (RL, ADMM-TV), `fbp.py`, `faststack.py` |
| `gaia2d/tools/` | Archive access, saving and plotting |
| `gaia2d/common/helpers.py` | Constants and coordinates |

Run the tests with `pytest tests`. See [docs/admm_tv.md](docs/admm_tv.md) for the ADMM-TV solver
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for software and data credits.
