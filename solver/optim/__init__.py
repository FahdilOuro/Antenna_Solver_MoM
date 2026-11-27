"""
Antenna optimisation building blocks.

reduced_model  -- exact P-port reduction of the MoM problem (ReducedMultiport)
farfield       -- exact radiation integral by triangle quadrature (RadiationOperator)
objectives     -- directivity, gain, realized gain
geometries     -- structured planar meshes without Gmsh (strip, loop, parallel strips)
threads        -- BLAS thread limiting for small-matrix loops

The ports themselves (Port, port_from_cut, incidence_matrix, ...) are in
solver.utils.ports, shared by the whole solver.

See solver/optim/README.md.
"""

from solver.optim.reduced_model import ReducedMultiport, PortSolution
from solver.optim.farfield import RadiationOperator

__all__ = ["ReducedMultiport", "PortSolution", "RadiationOperator"]
