"""Shared fixtures of the interface tests."""

import pytest

# The strip dipole of examples/strip_dipole: 2 m x 20 mm in the plane z = 0,
# along y, one element across its width, so that the edges across the strip
# are perpendicular to y (where a delta-gap port can sit).
STRIP_LENGTH, STRIP_WIDTH, STRIP_MESH_SIZE = 2.0, 0.02, 0.1


@pytest.fixture(scope="session")
def strip_msh(tmp_path_factory):
    """A Gmsh mesh of the strip dipole (40 triangles, 39 RWG edges)."""
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path_factory.mktemp("strip") / "strip.msh"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)  # the same mesh at every run
        gmsh.model.add("strip")
        gmsh.model.occ.addRectangle(-STRIP_WIDTH / 2, -STRIP_LENGTH / 2, 0,
                                    STRIP_WIDTH, STRIP_LENGTH)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", STRIP_MESH_SIZE)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path
