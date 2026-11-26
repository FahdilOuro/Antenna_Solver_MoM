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
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


class PortDefinitionError(ValueError):
    """Raised when a port cannot be defined unambiguously on the RWG mesh."""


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


def incidence_matrix(ports: Sequence[Port], edges) -> np.ndarray:
    """
    A = [a_1 ... a_P], shape (N, P).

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
