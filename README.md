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
gaia2d reconstruct ID --motion none             # galaxies and quasars
```

For a crowded field, fit the windows of every DR4 source in a cone together, here within 2 arcsec:

```bash
gaia2d joint-reconstruct ID 2
```

It takes the same options, except that `--method fbp` is not available.

| Option | Meaning | Default |
| --- | --- | --- |
| `--method` | `rl`, `os_em`, `admm_tv`, `fbp`, `faststack` | `rl` |
| `--psf` | `none` (top-hat response), `empirical` (`rl`, `os_em`, `admm_tv`), `mean2d` (`rl` only) | `none` |
| `--smooth-sigma` | Gaussian smoothing per RL iteration [pixels] | 0.75, or 0 with a PSF |
| `--iterations` | For `rl`, `os_em` and `admm_tv` | 200; 20 for `os_em` |
| `--subsets` | Groups of transits, for `os_em` | 10 |
| `--fov`, `--pixel-size` | [arcsec] | 3 (wider for a joint fit), 0.02 |
| `--motion` | Source motion to remove: `fit`, `gaia` (catalogue), `none` | `fit`; `gaia` for a joint fit |
| `--stack/--no-stack` | Sum the CCDs of each transit, or fit each one | stack |
| `--min-ccds` | With the empirical LSF, solve only for pixels covered by this many CCDs | 5 |

`os_em` is ordered-subsets EM ([Hudson & Larkin 1994](https://doi.org/10.1109/42.363108)): RL updates from
one group of transits at a time. 20 passes over 10 subsets approximate 200 RL iterations, several times
faster, but it has a higher false-alarm level, so it recovers fewer faint companions than RL.

`gaia2d reconstruct --help` lists the rest. From Python:

```python
import gaia2d
rec = gaia2d.reconstruct(2202703050388170880, psf='empirical')
rec.image                     # 2D array, divided by the primary's peak; rec.fov, rec.pixel_size [arcsec]
rec.plot()                    # in a notebook, evaluating `rec` alone also shows it
field = gaia2d.joint_reconstruct(2202703050388170880, radius=2)
```

Plotting options, for one reconstruction or several side by side with the same field of view:

```python
plain = gaia2d.reconstruct(2202703050388170880)
gaia2d.plot([plain, rec], extent=1.0, colorbar=True, save='comparison')   # comparison.png and .pdf
gaia2d.plot(rec, stretch='asinh', ax=my_axes)                              # into your own figure
old = gaia2d.load('path/to/output_dir')                                     # a saved reconstruction
```

`gaia2d.plot` returns the axes, so you can add markers or annotations. Each panel is scaled to its own
primary peak, with a log stretch over 3 decades by default (`decades=`), and east to the left.
`result, output_dir = gaia2d.reconstruct(...)` still works; `rec.result` holds everything the solver returned.

## Finding companions

```python
cands = rec.find_candidates()          # or gaia2d.find_candidates(rec, far=0.01)
cands[cands['detected']]               # above the 1% false-alarm threshold from single stars
rec.plot(candidates=cands)             # solid circles: detected; dotted: sigma_t >= 3 only
```

Every local maximum within 0.1-0.7 arcsec of the primary (`search=`) gets two significances:

- `sigma_t`: the Student-t aperture test of high-contrast imaging (Mawet et al. 2014). Apertures of
  0.1 arcsec diameter fill the ring at the candidate's separation, and their scatter sets the noise.
  It ranks candidates, but it is not a false-alarm rate: with the default settings, 35% of single stars
  have a candidate above 5 sigma somewhere (95% with `psf='empirical'`).
- `detected`, `p_null`, `sigma_null`: the candidate's flux ratio against the brightest candidate in the
  same annulus around about 450 Euclid-confirmed single stars of the same G (1-mag bins, G 16-21),
  reconstructed by this package. `detected` means that fewer than `far` (default 1%) of single stars
  show a candidate this bright there. `sigma_null_model` extrapolates past the brightest null.

The null thresholds ship for the default settings with `psf='none'` and `psf='empirical'`; with other
settings these columns are NaN. `delta_g` is the candidate's contrast and `delta_g_limit` the threshold's.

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

With `--psf empirical`, RL uses the line-spread function (LSF) of each CCD window. The tables in
`gaia2d/instrument/dr4_lsf/` give the along-scan profile as a function of CCD, field of view, position on the CCD, time, colour and magnitude. They were fitted to ungated
1D windows at G = 13-19. Brighter stars, whose 2D windows are summed to 1D, and gated windows use the
nearest 1D profile. In a joint fit, each window uses the LSF of the source it was assigned to.

## Layout

| Location | Contents |
| --- | --- |
| `gaia2d/cli.py`, `run.py` | Command line; settings, download and saving |
| `gaia2d/instrument/` | Epoch images, empirical LSF, Rowell et al. PSF |
| `gaia2d/recon/` | `main.py` (joint fits, solver choice), `rl.py` (RL, ADMM-TV), `osem.py` (ordered-subsets EM), `fbp.py`, `faststack.py` |
| `gaia2d/tools/` | Archive access, saving and plotting |
| `gaia2d/common/helpers.py` | Constants and coordinates |

Run the tests with `pytest tests`. See [docs/admm_tv.md](docs/admm_tv.md) for the ADMM-TV solver
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for software and data credits.
