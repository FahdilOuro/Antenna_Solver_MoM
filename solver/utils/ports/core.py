"""
Ports of an RWG mesh: the Port object and the incidence matrix.

A port p is a set of RWG edges S_p that together form a cut across a strip,
plus a unit vector u_p giving the positive current direction across that cut.
Its incidence vector a_p in R^N is

    (a_p)_n = s_n * l_n   if n in S_p,   0 otherwise,
    s_n     = sign( (c_n^- - c_n^+) . u_p ),

where l_n is the edge length and c_n^+/- the centroids of the triangles T_n^+/-.

Why this is the right vector (conventions checked in solver.utils.impmet):

  * The RWG function f_n carries current from T_n^+ to T_n^- across edge n,
    and its normal component on the edge is 1, so the total current crossing
    edge n in the T^+ -> T^- direction is l_n * I_n. Hence the current across
    the port, counted positive along u_p, is

        i_p = a_p^T I.

  * A delta-gap voltage v_p across the cut, i.e. E_inc = v_p delta(n) u_p,
    tested with f_m gives  <f_m, E_inc> = s_m l_m v_p  (Makarov's V_m = l_m V
    generalised to several edges and to either edge orientation), so

        V = a_p v_p.

  * A lumped load Z_L on a single-edge port is therefore  Z += Z_L a_p a_p^T,
    i.e. Z_mm += l_m^2 Z_L -- exactly rwg3.calculate_z_matrice_lumped_elements.

With P ports, A = [a_1 ... a_P] (N x P):  V = A v,  i = A^T I.

The functions that build a Port from a geometry are in delta_gap.py.

Every port model, one formula
-----------------------------
The enhanced gap source (enhanced_gap.py) is also described by a real vector
b_p on the RWG edges: eq. (7) of Ding et al. is linear in the gap voltage, so
V = b_p v_p. Any object with `name`, `edge_indices` and `incidence_vector(edges)`
is a port (PortLike), and for all of them

    V = B v,   i_p = b_p^T I,   Z_in,p = v_p / i_p,   S_p = 1/2 v_p i_p*.

For an enhanced gap with non-overlapping ports, Z_in,p = v_p / i_p equals the
impedance rwg4.compute_port_results derives from the complex power
1/2 sum V_n I_n* over the feeding edges (b_p is real), so the two definitions
agree; i_p itself is the physical current b_p^T I, without the phase factor
e^{-j phase} of compute_port_results' 'gap_current'.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


class PortDefinitionError(ValueError):
    """Raised when a port cannot be defined unambiguously on the RWG mesh."""


class PortLike(Protocol):
    """What every port model provides (Port, EnhancedGapPort)."""
    name: str
    edge_indices: np.ndarray

    def incidence_vector(self, edges) -> np.ndarray:
        """Real vector b_p, shape (N,): V = b_p v_p, i_p = b_p^T I."""
        ...


def _points_array(points):
    """Accept a Points object or a raw (3, N_points) array."""
    return np.asarray(points.points if hasattr(points, "points") else points, dtype=float)


def _unit(vector, what):
    v = np.asarray(vector, dtype=float).reshape(-1)
    if v.shape != (3,):
        raise PortDefinitionError(f"{what} must be a 3-vector, got shape {np.shape(vector)}.")
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0.0:
        raise PortDefinitionError(f"{what} must be a non-zero finite 3-vector, got {v}.")
    return v / norm


@dataclass(frozen=True, eq=False)
class Port:
    """
    One port: a cut made of RWG edges with a positive current direction.

    Attributes
    ----------
    name         : str               label used in results
    edge_indices : (n_p,) int        RWG edges forming the cut
    signs        : (n_p,) float      s_n = +1/-1, orientation of each edge w.r.t. `direction`
    direction    : (3,) float        unit vector u_p, positive current direction across the cut

    The arrays are stored as read-only copies so a Port can be shared safely.
    """
    name: str
    edge_indices: np.ndarray
    signs: np.ndarray
    direction: np.ndarray

    def __post_init__(self):
        idx = np.array(self.edge_indices, dtype=np.int64).reshape(-1)
        sg = np.array(self.signs, dtype=np.float64).reshape(-1)
        u = _unit(self.direction, f"Port '{self.name}' direction")
        if idx.size == 0:
            raise PortDefinitionError(f"Port '{self.name}' has no edge.")
        if sg.shape != idx.shape:
            raise PortDefinitionError(
                f"Port '{self.name}': {idx.size} edge indices but {sg.size} signs.")
        if not np.all(np.isin(sg, (-1.0, 1.0))):
            raise PortDefinitionError(f"Port '{self.name}': signs must all be +1 or -1, got {sg}.")
        if np.any(idx < 0):
            raise PortDefinitionError(f"Port '{self.name}': negative edge index in {idx}.")
        if np.unique(idx).size != idx.size:
            raise PortDefinitionError(f"Port '{self.name}': the same edge is listed twice in {idx}.")
        for arr in (idx, sg, u):
            arr.setflags(write=False)
        object.__setattr__(self, "edge_indices", idx)
        object.__setattr__(self, "signs", sg)
        object.__setattr__(self, "direction", u)

    @property
    def n_edges(self) -> int:
        return int(self.edge_indices.size)

    def width(self, edges) -> float:
        """Total length of the cut, sum_{n in S_p} l_n (m)."""
        return float(np.sum(np.asarray(edges.edges_length)[self.edge_indices]))

    def incidence_vector(self, edges) -> np.ndarray:
        """
        a_p, shape (N,):  (a_p)_n = s_n l_n for n in S_p, 0 elsewhere.

        Delta-gap excitation V = a_p v_p ; port current i_p = a_p^T I.
        """
        n_total = int(edges.total_number_of_edges)
        if self.edge_indices.max() >= n_total:
            raise PortDefinitionError(
                f"Port '{self.name}' refers to edge {int(self.edge_indices.max())} but the mesh "
                f"has only {n_total} RWG edges. Was the port built on a different mesh (or "
                f"before filter_complexes_jonctions removed edges)?")
        a = np.zeros(n_total, dtype=np.float64)
        a[self.edge_indices] = self.signs * np.asarray(edges.edges_length)[self.edge_indices]
        return a


def incidence_matrix(ports: Sequence[PortLike], edges) -> np.ndarray:
    """
    A = [a_1 ... a_P], shape (N, P), for ports of any model (they may be mixed).

    Raises PortDefinitionError if the list is empty, if two ports share a name,
    or if two ports share an edge (the ports would not be independent
    terminals: V = A v would add both voltages on the shared edge).
    """
    ports = list(ports)
    if not ports:
        raise PortDefinitionError("At least one port is required.")
    names = [p.name for p in ports]
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise PortDefinitionError(f"Port names must be unique; duplicated: {dupes}.")

    owner = {}
    for p in ports:
        for e in p.edge_indices.tolist():
            if e in owner:
                raise PortDefinitionError(
                    f"Ports '{owner[e]}' and '{p.name}' share edge {e}. Two ports cannot "
                    f"overlap: move one cut to another line of edges.")
            owner[e] = p.name

    return np.column_stack([p.incidence_vector(edges) for p in ports])


def _port_voltages(ports, voltages) -> np.ndarray:
    v = np.asarray(voltages, dtype=complex).reshape(-1)
    if v.shape != (len(ports),):
        raise PortDefinitionError(
            f"{len(ports)} port(s) but {v.size} voltage(s): give one complex voltage per port.")
    return v


def excitation_vector(ports: Sequence[PortLike], edges, voltages) -> np.ndarray:
    """
    V = B v, shape (N,), complex: the right-hand side for port voltages v.

    voltages : one complex value per port, v_p = amplitude * exp(1j * phase)
               (phase in radians), in volts.

    The ports are checked as in incidence_matrix (unique names, no shared edge).
    """
    ports = list(ports)
    v = _port_voltages(ports, voltages)
    return incidence_matrix(ports, edges) @ v


@dataclass(frozen=True)
class PortResult:
    """
    What a solved current I gives at one port.

    voltage        : v_p, the source voltage (V)
    current        : i_p = b_p^T I, the current across the port (A)
    impedance      : Z_in = v_p / i_p (Ohm); inf if i_p = 0
    power          : P = 1/2 Re(v_p i_p*), active power delivered by the port (W)
    reactive_power : Q = 1/2 Im(v_p i_p*) (var)
    """
    name: str
    voltage: complex
    current: complex
    impedance: complex
    power: float
    reactive_power: float


def port_results(ports: Sequence[PortLike], edges, current, voltages) -> list[PortResult]:
    """
    Per-port voltage, current, input impedance and power, for any port model.

    current  : (N,) complex, the solution I of Z I = V
    voltages : one complex value per port, the v_p used to build V

    With several ports driven together, Z_in,p is the active impedance of port
    p (the others driven too), as in rwg4.compute_port_results.
    """
    ports = list(ports)
    v = _port_voltages(ports, voltages)
    I = np.asarray(current, dtype=complex).reshape(-1)
    B = incidence_matrix(ports, edges)
    if I.shape != (B.shape[0],):
        raise ValueError(f"current must have shape ({B.shape[0]},), got {I.shape}.")
    i = B.T @ I
    results = []
    for port, v_p, i_p in zip(ports, v, i):
        s = 0.5 * v_p * np.conj(i_p)
        z = v_p / i_p if i_p != 0 else complex(np.inf)
        results.append(PortResult(name=port.name, voltage=complex(v_p), current=complex(i_p),
                                  impedance=complex(z), power=float(s.real),
                                  reactive_power=float(s.imag)))
    return results
