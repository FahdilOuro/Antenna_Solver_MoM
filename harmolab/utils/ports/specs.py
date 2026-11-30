"""
Port specifications: where a port is, described by geometry only.

A specification does not depend on the mesh. It is what the high-level
solvers take (radiation_algorithm, frequency_sweep, calculate_current_radiation)
and what a project will store: those solvers build the mesh themselves, so the
port can only be placed on the RWG edges once the mesh exists. `.resolve(...)`
does that, with every check of delta_gap / enhanced_gap.

    EnhancedGap("feed", feed_point=(0, 0, 0), axis="x", gap_width=1e-3)    Ding et al. 2013
    DeltaGapCut("feed", p_start=(0, -w/2, 0), p_end=(0, w/2, 0), direction=(1, 0, 0))
    DeltaGapEdge("feed", point=(0, 0, 0), direction=(1, 0, 0))             one RWG edge

All lengths in metres. The excitation (one complex voltage per port) is given
separately: a port says where and how, the voltage says how much.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np

from harmolab.utils.ports.core import PortDefinitionError, PortLike, incidence_matrix
from harmolab.utils.ports.delta_gap import port_from_cut, port_from_edge
from harmolab.utils.ports.enhanced_gap import _AXES, enhanced_gap_port


def _check_name(name):
    if not isinstance(name, str) or not name.strip():
        raise PortDefinitionError(f"A port needs a non-empty name, got {name!r}.")


def _vector3(value, what, name, nonzero=False):
    """A finite 3-vector as a tuple of floats (hashable, so the spec stays frozen)."""
    try:
        v = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise PortDefinitionError(f"Port '{name}': {what} must be 3 numbers, got {value!r}.") from None
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise PortDefinitionError(f"Port '{name}': {what} must be 3 finite numbers, got {value!r}.")
    if nonzero and not np.any(v):
        raise PortDefinitionError(f"Port '{name}': {what} must not be the zero vector.")
    return tuple(float(x) for x in v)


def _positive(value, what, name):
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise PortDefinitionError(f"Port '{name}': {what} must be a number, got {value!r}.") from None
    if not (np.isfinite(x) and x > 0):
        raise PortDefinitionError(f"Port '{name}': {what} must be > 0, got {value!r}.")
    return x


@dataclass(frozen=True)
class EnhancedGap:
    """Enhanced gap source (Ding et al. 2013): uniform field V/W in a cube of side
    `gap_width` centred on `feed_point`, along `axis`. Resolves to EnhancedGapPort."""
    name: str
    feed_point: tuple
    axis: str
    gap_width: float

    def __post_init__(self):
        _check_name(self.name)
        object.__setattr__(self, "feed_point", _vector3(self.feed_point, "feed_point", self.name))
        if self.axis not in _AXES:
            raise PortDefinitionError(
                f"Port '{self.name}': axis must be 'x', 'y' or 'z', got {self.axis!r}.")
        object.__setattr__(self, "gap_width", _positive(self.gap_width, "gap_width", self.name))

    @property
    def location(self) -> np.ndarray:
        """Point shown as the feed in plots (m)."""
        return np.array(self.feed_point)

    def resolve(self, points, triangles, edges, vecteurs_rho):
        return enhanced_gap_port(points, triangles, edges, vecteurs_rho, self.feed_point,
                                 self.axis, self.gap_width, self.name)


@dataclass(frozen=True)
class DeltaGapCut:
    """Delta gap across the cut [p_start, p_end] made of RWG edges, current
    positive along `direction`. Resolves to Port (port_from_cut)."""
    name: str
    p_start: tuple
    p_end: tuple
    direction: tuple
    tol: float = 1e-9

    def __post_init__(self):
        _check_name(self.name)
        object.__setattr__(self, "p_start", _vector3(self.p_start, "p_start", self.name))
        object.__setattr__(self, "p_end", _vector3(self.p_end, "p_end", self.name))
        object.__setattr__(self, "direction",
                           _vector3(self.direction, "direction", self.name, nonzero=True))
        object.__setattr__(self, "tol", _positive(self.tol, "tol", self.name))

    @property
    def location(self) -> np.ndarray:
        """Middle of the cut (m)."""
        return 0.5 * (np.array(self.p_start) + np.array(self.p_end))

    def resolve(self, points, triangles, edges, vecteurs_rho=None):
        return port_from_cut(points, triangles, edges, self.p_start, self.p_end, self.direction,
                             self.name, tol=self.tol)


@dataclass(frozen=True)
class DeltaGapEdge:
    """Delta gap on the single RWG edge nearest to `point` that lies across
    `direction` (rule of the lumped loads). Resolves to Port (port_from_edge)."""
    name: str
    point: tuple
    direction: tuple
    orientation_tol: float = 1e-3

    def __post_init__(self):
        _check_name(self.name)
        object.__setattr__(self, "point", _vector3(self.point, "point", self.name))
        object.__setattr__(self, "direction",
                           _vector3(self.direction, "direction", self.name, nonzero=True))
        object.__setattr__(self, "orientation_tol",
                           _positive(self.orientation_tol, "orientation_tol", self.name))

    @property
    def location(self) -> np.ndarray:
        return np.array(self.point)

    def resolve(self, points, triangles, edges, vecteurs_rho=None):
        return port_from_edge(points, triangles, edges, self.point, self.direction, self.name,
                              orientation_tol=self.orientation_tol)


PortSpec = Union[EnhancedGap, DeltaGapCut, DeltaGapEdge]


def check_ports_and_voltages(specs: Sequence, voltages) -> tuple[list, np.ndarray]:
    """
    Cheap checks done before any mesh work: at least one port, every item a
    port specification, unique names, one complex voltage per port.
    Returns (list of specs, complex voltages).
    """
    specs = list(specs) if specs is not None else []
    if not specs:
        raise PortDefinitionError("At least one port is required.")
    for s in specs:
        if not isinstance(s, (EnhancedGap, DeltaGapCut, DeltaGapEdge)):
            raise PortDefinitionError(
                f"{s!r} is not a port specification: use EnhancedGap, DeltaGapCut or "
                f"DeltaGapEdge (harmolab.utils.ports).")
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise PortDefinitionError(f"Port names must be unique; duplicated: {dupes}.")
    v = np.asarray(voltages, dtype=complex).reshape(-1)
    if v.shape != (len(specs),):
        raise PortDefinitionError(
            f"{len(specs)} port(s) but {v.size} voltage(s): give one complex voltage per port "
            f"(amplitude * np.exp(1j * phase), phase in radians), in the order of the ports.")
    if not np.all(np.isfinite(v)):
        raise PortDefinitionError(f"Port voltages must be finite, got {v}.")
    return specs, v


def resolve_ports(specs: Sequence[PortSpec], points, triangles, edges, vecteurs_rho) -> list[PortLike]:
    """
    Place every port on the RWG mesh. Raises PortDefinitionError (or its
    subclass GapSourceError) with a message saying what to fix if a port finds
    no edge, has a bad direction, or two ports share an edge.
    """
    specs = list(specs)
    if not specs:
        raise PortDefinitionError("At least one port is required.")
    ports = [s.resolve(points, triangles, edges, vecteurs_rho) for s in specs]
    incidence_matrix(ports, edges)   # unique names, no shared edge
    return ports
