"""interface/core/simulation.py: port placement and runs, against the solver itself.

The front end must give exactly what a notebook gives with harmolab's
radiation_algorithm on the same mesh: the tests compare the two.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh")

from interface.core import PortDef, Project, StudyDef, load_msh  # noqa: E402
from interface.core.simulation import (  # noqa: E402
    COMPLETED, FAILED, STOPPED, PortPlacementError, SimulationError, SolverMesh, check_ports,
    latest_completed_run, list_runs, load_run, locate_port, mark_stopped, prepare_run,
    reflection_coefficient, execute_run,
)

REPO = Path(__file__).resolve().parents[2]
FEED = PortDef("feed", point=(0.0, 0.0, 0.0), direction=(0.0, 1.0, 0.0))
FREQUENCY = 75e6
STRIP_WIDTH = 0.02  # m, the strip of conftest.strip_msh


@pytest.fixture(scope="module")
def solver_mesh(strip_msh):
    return SolverMesh(load_msh(strip_msh))


@pytest.fixture
def project(tmp_path, strip_msh):
    """A project with the strip, the centre port and a study at 75 MHz."""
    p = Project.create(tmp_path / "strip", "Strip dipole")
    p.import_mesh(strip_msh)
    p.add_port(FEED)
    p.set_study(StudyDef(FREQUENCY))
    return p


@pytest.fixture(scope="module")
def direct_result(strip_msh, tmp_path_factory):
    """radiation_algorithm called as in a notebook (setup_save_file_paths)."""
    from harmolab.src.radiation_algorithm.radiation_algorithm import radiation_algorithm
    from harmolab.utils.file_path import setup_save_file_paths
    from harmolab.utils.ports import DeltaGapEdge

    folder = tmp_path_factory.mktemp("notebook")
    cwd = os.getcwd()
    os.chdir(folder)  # setup_save_file_paths writes data/ in the current folder
    try:
        path = setup_save_file_paths("strip")
        shutil.copyfile(strip_msh, path.msh)
        return radiation_algorithm(path, FREQUENCY, [DeltaGapEdge("feed", (0, 0, 0), (0, 1, 0))],
                                   [1.0], show=False)
    finally:
        os.chdir(cwd)


# ---------------------------------------------------------------- mesh, ports

def test_solver_mesh_has_the_solver_triangle_order(strip_msh, tmp_path):
    """|J| per triangle is drawn on the interface's mesh: the orders must agree."""
    from harmolab.rwg.rwg1 import load_mesh_file
    from harmolab.utils.mesh.gmsh_function import extract_msh_to_mat

    extract_msh_to_mat(str(strip_msh), str(tmp_path / "strip.mat"))
    p, t = load_mesh_file(str(tmp_path / "strip.mat"))
    mesh = load_msh(strip_msh)
    np.testing.assert_array_equal(p, mesh.points.T)
    np.testing.assert_array_equal(t[:3], mesh.triangles.T)
    np.testing.assert_array_equal(t[3], mesh.surface_tags)


def test_solver_mesh_unknowns(solver_mesh, direct_result):
    assert solver_mesh.n_unknowns == direct_result.current.size == 39


def test_locate_port_finds_the_centre_edge(solver_mesh):
    placement = locate_port(solver_mesh, FEED)
    np.testing.assert_allclose(placement.midpoint, [0, 0, 0], atol=1e-12)
    assert placement.length == pytest.approx(STRIP_WIDTH)
    np.testing.assert_allclose(placement.direction, [0, 1, 0])
    # The edge crosses the strip: along x.
    np.testing.assert_allclose(sorted(placement.endpoints[:, 0]), [-STRIP_WIDTH / 2, STRIP_WIDTH / 2])


def test_locate_port_takes_the_nearest_edge(solver_mesh):
    placement = locate_port(solver_mesh, PortDef("p", (0.0, 0.33, 0.0), (0.0, 1.0, 0.0)))
    assert placement.midpoint[1] == pytest.approx(0.3)  # edges every 0.1 m along the strip


def test_locate_port_without_edge_across_the_direction(solver_mesh):
    with pytest.raises(PortPlacementError, match="no RWG edge is perpendicular"):
        locate_port(solver_mesh, PortDef("p", (0.0, 0.0, 0.0), (1.0, 1.0, 0.0)))


def test_check_ports_refuses_two_ports_on_one_edge(solver_mesh):
    twin = PortDef("twin", (0.0, 0.01, 0.0), (0.0, 1.0, 0.0))
    with pytest.raises(PortPlacementError, match="'feed' and 'twin' are on the same mesh edge"):
        check_ports(solver_mesh, [FEED, twin])


# ---------------------------------------------------------------- runs

@pytest.mark.parametrize("change, match", [
    (lambda p: p.remove_port("feed"), "no port"),
    (lambda p: p.set_study(None), "study is not set up"),
])
def test_prepare_run_refuses_an_incomplete_project(project, change, match):
    change(project)
    with pytest.raises(SimulationError, match=match):
        prepare_run(project)
    assert list_runs(project) == []


def test_prepare_run_refuses_a_project_without_mesh(tmp_path):
    with pytest.raises(SimulationError, match="no mesh"):
        prepare_run(Project.create(tmp_path / "p", "P"))


def test_run_gives_what_a_notebook_gives(project, direct_result):
    run = execute_run(prepare_run(project))
    assert run.status == COMPLETED
    port = run.ports[0]
    expected = direct_result.ports[0]
    assert port.impedance == expected.impedance          # same code path: bit for bit
    assert port.current == expected.current
    assert port.power == expected.power
    np.testing.assert_array_equal(run.surface_current(), direct_result.surface_current_density)
    assert run.frequency == FREQUENCY and run.n_unknowns == 39 and run.n_triangles == 40
    assert port.s11 == pytest.approx((expected.impedance - 50) / (expected.impedance + 50))


def test_run_folder(project):
    run_dir = prepare_run(project)
    assert run_dir.parent == project.runs_dir
    assert load_run(run_dir).status == "running"
    execute_run(run_dir)
    names = sorted(p.name for p in run_dir.iterdir())
    assert names == ["far_field.npz", "mesh.mat", "mesh_current.mat", "mesh_impedance.mat",
                     "mesh_mesh1.mat", "mesh_mesh2.mat", "run.json", "solver.log",
                     "surface_current.npy"]
    raw = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert raw["status"] == COMPLETED and raw["error"] is None
    assert raw["inputs"]["mesh"]["sha256"] == project.data.mesh.sha256
    assert raw["inputs"]["ports"][0]["name"] == "feed"
    assert raw["solver"]["package"] == "harmolab" and raw["duration_s"] > 0
    assert "Z_in" in (run_dir / "solver.log").read_text(encoding="utf-8")
    # Nothing written outside the run folder (the solver's data/ folders).
    assert sorted(p.name for p in project.path.iterdir()) == ["meshes", "project.json", "runs"]


def test_far_field_of_the_half_wave_dipole(project, direct_result):
    """The 2 m strip at 75 MHz is a half-wave dipole: D = 1.64 (2.15 dBi) broadside,
    i.e. on the whole xz plane (the strip lies along y), the null along its axis,
    and the radiated power equal to the input power (a PEC strip has no loss)."""
    run = execute_run(prepare_run(project))
    pattern = run.far_field_pattern()
    d_max, theta, phi = pattern.max_directivity()
    assert d_max == pytest.approx(1.64, abs=0.03)
    assert abs(np.sin(theta) * np.sin(phi)) < 1e-9          # r_hat . y = 0: broadside
    _, broadside = pattern.cut_intensity("phi=0")             # the xz plane: flat
    np.testing.assert_allclose(4 * np.pi * broadside / pattern.radiated_power, d_max, rtol=2e-3)
    assert pattern.radiated_power == pytest.approx(run.accepted_power, rel=0.03)
    assert run.far_field["max_directivity"] == pytest.approx(d_max)
    assert run.far_field["radiated_power"] == pytest.approx(pattern.radiated_power)
    angles, intensity = pattern.cut_intensity("phi=90")      # yz plane: the strip's axis
    along_axis = intensity[np.isclose(np.rad2deg(angles), 90.0)]
    assert along_axis.max() < 1e-3 * intensity.max()


def test_result_is_outdated_when_the_project_changes(project):
    run = execute_run(prepare_run(project))
    assert run.matches(project)
    project.replace_port("feed", PortDef("feed", (0.0, 0.1, 0.0), (0.0, 1.0, 0.0)))
    assert not run.matches(project)
    project.replace_port("feed", FEED)
    assert run.matches(project)
    project.set_study(StudyDef(80e6))
    assert not run.matches(project)


def test_run_uses_the_inputs_it_was_prepared_with(project):
    run_dir = prepare_run(project)
    project.set_study(StudyDef(80e6))  # changed while the run waits
    assert execute_run(run_dir).frequency == FREQUENCY


def test_failed_run_is_recorded(project):
    run_dir = prepare_run(project)
    project.mesh_file.write_bytes(project.mesh_file.read_bytes() + b"\n")
    with pytest.raises(SimulationError, match="changed since the run was prepared"):
        execute_run(run_dir)
    run = load_run(run_dir)
    assert run.status == FAILED and "changed since" in run.error
    assert "Traceback" in (run_dir / "solver.log").read_text(encoding="utf-8")
    assert latest_completed_run(project) is None


def test_latest_completed_run(project):
    assert latest_completed_run(project) is None
    first = execute_run(prepare_run(project))
    stopped = prepare_run(project)
    mark_stopped(stopped)
    assert load_run(stopped).status == STOPPED
    (project.runs_dir / "zz_damaged").mkdir()
    (project.runs_dir / "zz_damaged" / "run.json").write_text("{", encoding="utf-8")
    assert latest_completed_run(project).id == first.id


def test_mark_stopped_leaves_a_finished_run(project):
    run = execute_run(prepare_run(project))
    mark_stopped(run.path)
    assert load_run(run.path).status == COMPLETED


@pytest.mark.parametrize("z, z0, expected", [
    (50, 50, 0),
    (100, 50, 1 / 3),
    (0, 50, -1),
    (complex(float("inf"), 0), 50, 1),
])
def test_reflection_coefficient(z, z0, expected):
    assert reflection_coefficient(complex(z), z0) == pytest.approx(expected)


def test_run_worker_process(project):
    """What the window starts: python -m interface.core.run_worker <run folder>."""
    run_dir = prepare_run(project)
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))
    done = subprocess.run([sys.executable, "-m", "interface.core.run_worker", str(run_dir)],
                          cwd=run_dir, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Z_in" in done.stdout
    assert load_run(run_dir).status == COMPLETED


def test_run_worker_arguments():
    from interface.core.run_worker import main
    assert main([]) == 2
