# Rowell et al. (2021), Figure 4

Eight digitized panels, saved independently of the Figure 11 AL LSFs:

- `fov1_g0` / `fov2_g0`: mean PSFs, converted from the figure's log10 colour scale to linear values.
- `fov{1,2}_g{1,2,3}`: signed basis components, retaining negative values.

Each panel has a compressed CSV (`al_pix,ac_pix,value`) and an NPZ containing
the same values on a rectangular grid. Coordinates are detector pixels. The
NPZ `value` array has shape `(392, 452)`: rows correspond to increasing AC,
columns to increasing AL. Plot with `origin='lower'`. The AL and AC detector
pixel angular scales differ; this is a detector-coordinate grid, not an
isotropic sky grid.

```python
import numpy as np

grid = np.load('data/rowell2021_fig4/fov1_g0.npz')
al, ac, mean_psf = grid['al_pix'], grid['ac_pix'], grid['value']

# Alternatively, numpy reads the compressed CSV directly:
table = np.genfromtxt('data/rowell2021_fig4/fov1_g0.csv.gz',
                      delimiter=',', names=True)
```

Run `scripts/digitize_rowell_fig4.py` with a Python environment containing
numpy, Pillow, and pypdf to regenerate. It extracts the embedded panel rasters
from `data/Rowell+2021.pdf` and inverts each panel's own colourbar. Calibration,
RGB matching residuals, and source information are in `manifest.json`.

The mean G0 PSFs have unit nested trapezoidal integral in AL/AC detector pixel
coordinates over the saved support. Their original digitized integrals and
scale factors are recorded in `manifest.json`. The signed G1-G3 bases retain
the paper's plotted amplitudes and are not unit-normalized or forced to zero
integral. No panel is extended beyond the finite plotted region. This assigns
unit flux to the saved mean PSF; it does not recover the missing wings.
Colour quantization and raster interpolation
limit precision; these are digitized illustrations, not original calibration
arrays. The means have logarithmic scales and the bases have individual linear
scales, which are handled separately.

Only the mean G0 is a standalone approximate PSF. G1-G3 are signed corrections.
An observation-specific PSF requires the other basis components and their
weights; Figure 4 does not provide those or a colour-dependent PSF family.

A visual check of all eight recovered panels is saved at
`plots/rowell2021_fig4_digitized.png`.
