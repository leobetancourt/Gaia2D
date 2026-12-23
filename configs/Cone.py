from dataclasses import dataclass

from gaia2d import Target


@dataclass(frozen=True)
class Cone(Target):
    """Joint fit of every DR4 source within 2 arcsec of a target."""

    source_id: int = 2202703050388170880
    radius: float = 2.0
