"""Base classes for configuration scripts (see configs/ for examples).

A config is a frozen dataclass. Its fields are the settings: override a default
by redeclaring the field, and add new fields freely. Every field also becomes a
command-line option of ``gaia2d run`` (``smooth_sigma`` -> ``--smooth-sigma``).
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Optional


@dataclass(frozen=True)
class Reconstruction(ABC):
    """Settings shared by real and simulated reconstructions."""

    fov: Optional[float] = None     # square field width [arcsec]; None = automatic
    pixel_size: float = .02         # [arcsec]
    method: str = 'rl'
    iterations: int = 200
    smooth_sigma: float = .75       # Gaussian smoothing per RL iteration [pixels]; 0 = off

    # Solvers this kind of config supports (not a setting).
    METHODS = ('rl',)

    def __post_init__(self):
        if '__dataclass_params__' not in vars(type(self)):
            raise TypeError(f'Decorate {type(self).__name__} with @dataclass(frozen=True); '
                            'otherwise its settings are silently ignored.')
        object.__setattr__(self, 'method', self.method.lower())
        if self.method not in self.METHODS:
            raise ValueError(f'method must be one of {", ".join(self.METHODS)}.')
        if self.iterations < 1:
            raise ValueError('iterations must be at least 1.')
        if not math.isfinite(self.smooth_sigma) or self.smooth_sigma < 0:
            raise ValueError('smooth_sigma must be finite and nonnegative.')
        if not math.isfinite(self.pixel_size) or self.pixel_size <= 0:
            raise ValueError('pixel_size must be finite and positive.')
        if self.fov is None:
            object.__setattr__(self, 'fov',
                               math.ceil(self.default_fov()/self.pixel_size)*self.pixel_size)
        if not math.isfinite(self.fov) or self.fov <= 0:
            raise ValueError('fov must be finite and positive.')
        n = self.fov/self.pixel_size
        if n < 1.5 or not math.isclose(n, round(n), rel_tol=1e-9):
            raise ValueError('fov/pixel_size must be an integer >= 2.')

    @abstractmethod
    def default_fov(self) -> float:
        """Field width used when ``fov`` is not set."""


@dataclass(frozen=True)
class Target(Reconstruction):
    """Real Gaia DR4 epoch images of one source, or of every source in a cone."""

    source_id: Optional[int] = None     # Gaia DR4 (not DR3) identifier
    radius: Optional[float] = None      # jointly fit all DR4 sources within this radius [arcsec]

    def __post_init__(self):
        if self.source_id is None or not 0 < self.source_id < 2**63:
            raise ValueError('source_id must be a positive DR4 int64 identifier.')
        if self.radius is not None and not 0 < self.radius <= 180*3600:
            raise ValueError('radius must be positive and at most 180 degrees (in arcsec).')
        super().__post_init__()
        if self.radius and self.fov < 2*self.radius:
            raise ValueError('fov must be at least twice radius to include the selected cone.')

    def default_fov(self) -> float:
        return max(6., 2*(self.radius or 0.)+4.)


@dataclass(frozen=True)
class Simulation(Reconstruction):
    """Simulated along-scan transits of a point-source scene."""

    pixel_size: float = .025
    n_ccd: int = 8
    add_noise: bool = True
    seed: int = 1
    tv_weight: float = .01              # admm_tv only

    METHODS = ('rl', 'admm_tv', 'fbp', 'faststack')

    @abstractmethod
    def sources(self):
        """Table of sources (see ``gaia2d.make_sources``). Windows are centred on row 0."""

    @abstractmethod
    def scan_angles(self):
        """Scan angles [rad], from north towards east, one per transit."""

    def default_fov(self) -> float:
        return 1.
