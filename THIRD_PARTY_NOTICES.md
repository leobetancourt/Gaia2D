# Third-party notices and scientific references

The root MIT license applies to original Gaia2D code. It does not relicense
upstream software, publications, reference figures or downloaded survey data.

## Gaia epoch-image visualiser

Gaia2D uses the unmodified `epoch-image-visualiser` package from
<https://gitlab.com/icc-ub/gaia/gaiadr4_epochimages>, pinned to revision
`0ee8960b678578943a661149e1da552891c94aaa` in `setup.py`.
The package is distributed under ESA-PL Permissive v2.5; its license is preserved
in [docs/licenses/epoch-image-visualiser.txt](docs/licenses/epoch-image-visualiser.txt).
The package is installed separately, not vendored here. Gaia2D adds its own
selection, geometry and reconstruction code around that interface.

## Digitized PSF/LSF numerical references

The small numerical tables under `gaia2d/instrument/reference/rowell2021_fig4/` and
`gaia2d/instrument/reference/rowell2021_fig11_lsf.csv` were digitized from Figures 4 and 11 of:

N. Rowell et al. (2021), *Gaia Early Data Release 3: Modelling and calibration
of Gaia's point and line spread functions*, Astronomy & Astrophysics **649**, A11.
<https://doi.org/10.1051/0004-6361/202039448>

These illustration-derived numerical approximations are not original Gaia
calibration arrays. Modifications include colourbar inversion, interpolation,
and unit-integral normalization of the mean profiles over the saved support.
The signed basis components retain the plotted amplitudes. Provenance and
limitations are recorded beside the tables. The original publication/figures
are not included, and no MIT relicensing of that publication is claimed.
Please cite the paper when using these references.

## Gaia DR4 empirical LSF

`gaia2d/instrument/dr4_lsf/` holds two Python modules and the WC1/WC2 tables from "Gaia DR4
empirical PSFs and LSFs", a GaiaMock3+ calibration snapshot of December 5, 2026. Only the
data path was changed. The software is under the MIT license in
`gaia2d/instrument/dr4_lsf/LICENSE-software.txt`; `PROVENANCE.json` records the origin.
GaiaMock3+ is at <https://github.com/cheyanneshariat/gaiamock3plus>. The models were estimated
from public Gaia DR4 CCD samples (ESA/Gaia/DPAC); they are not DPAC calibration products.

## Survey data

Gaia data downloaded by this package remain under ESA's terms and citation
requirements.
