from dataclasses import dataclass

import numpy as np

from gaia2d import Simulation, make_sources


@dataclass(frozen=True)
class Binary(Simulation):
    """Two simulated stars, seen by evenly spread scan angles."""

    separation: float = 0.3     # [arcsec], companion due east
    g_mag: float = 15.0
    delta_g: float = 1.5
    n_scans: int = 40

    def sources(self):
        flux_ratio = 10**(-0.4*self.delta_g)
        return make_sources(self.g_mag, [(self.separation, 0.0, flux_ratio)])

    def scan_angles(self):
        # For Gaia's real angles at a position: gaia2d.gaia_scan_angles(ra, dec) (needs gaiamock)
        return np.linspace(0, np.pi, self.n_scans, endpoint=False)
