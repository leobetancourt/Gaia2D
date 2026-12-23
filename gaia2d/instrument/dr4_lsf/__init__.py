"""Gaia DR4 empirical line-spread functions for 1D (WC1/WC2) windows.

The two response modules and their tables are copied from the "Gaia DR4 empirical
PSFs and LSFs" package (GaiaMock3+ calibration snapshot, 2026-12-05); only the
data path was changed. See PROVENANCE.json and LICENSE-software.txt. The bright-star
2D PSF of that package is not included, so only `FaintLineResponse` is supported.
"""
from .dr4_faint_response import FaintLineResponse
from .dr4_line_response import interpolate
