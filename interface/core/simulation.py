"""Simulations of a project: place the ports on the mesh, run the solver, read the results.

The physics is the solver's: ports are placed by harmolab.utils.ports.DeltaGapEdge
and a run is one call to harmolab's radiation_algorithm, the function the
notebooks use. This module only prepares its inputs and stores its outputs.

A run is a folder `runs/<id>/` of the project (format in interface/README.md, "Runs"):

    run.json             inputs (copy of the mesh, ports and study entries),
                         solver version, status, results
    solver.log           everything the solver printed
    surface_current.npy  |J| per triangle (A/m), in the order of the mesh triangles
    far_field.npz        far field F_theta, F_phi on a theta-phi grid and on the
                         principal cuts (harmolab.efield.far_field.FarFieldPattern)
    mesh*.mat            intermediate files of radiation_algorithm (mesh, RWG
                         data, impedance matrix, currents)

The window runs the solver in another process (`python -m
interface.core.run_worker <run folder>`, see run_worker.py), so that it stays
responsive and a run can be stopped. `execute_run` is what that process does;
the tests call it directly.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from interface.core.mesh_model import SurfaceMesh
from interface.core.units import format_frequency
from interface.core.project import (
    PROJECT_FILENAME, RUNS_DIR, PortDef, Project, port_to_dict, study_to_dict,
)

# Version of the run.json format (independent of the project format).
RUN_FORMAT_VERSION = 1
RUN_FILENAME = "run.json"
LOG_FILENAME = "solver.log"
CURRENT_FILENAME = "surface_current.npy"
FAR_FIELD_FILENAME = "far_field.npz"
# Base name of the solver's intermediate files in the run folder (mesh.mat,
# mesh_mesh1.mat, ...). radiation_algorithm also uses it as a plot title.
SOLVER_FILES_NAME = "mesh"

# Values of run.json "status".
RUNNING, COMPLETED, FAILED, STOPPED = "running", "completed", "failed", "stopped"


class SimulationError(Exception):
    """A run cannot be prepared, or a run folder cannot be read."""


class PortPlacementError(SimulationError):
    """A port finds no edge of the mesh (the message says what to change)."""


# ---------------------------------------------------------------------------
# The mesh as the solver sees it, and port placement
# ---------------------------------------------------------------------------

class SolverMesh:
    """Points, triangles and RWG edges built by the solver from a SurfaceMesh.

    The same steps as radiation_algorithm (rwg1: edges, T-junction filter,
    edge lengths), on the arrays already in memory. The interface and the
    solver read the .msh file the same way (Gmsh nodes, then the triangles of
    each surface in turn), so triangle k here is triangle k of the solver.
    """

    def __init__(self, mesh: SurfaceMesh):
        from harmolab.rwg.rwg1 import Points, Triangles, filter_complexes_jonctions

        p = np.ascontiguousarray(mesh.points.T, dtype=float)                     # (3, N)
        t = np.vstack([mesh.triangles.T, mesh.surface_tags[np.newaxis, :]]).astype(int)  # (4, M)
        self.points = Points(p)
        self.triangles = Triangles(t)
        with contextlib.redirect_stdout(io.StringIO()):  # the solver's messages
            self.triangles.calculate_triangles_area_and_center(self.points)
            self.edges = self.triangles.get_edges()
            filter_complexes_jonctions(self.points, self.triangles, self.edges)
            self.edges.compute_edges_length(self.points)

    @property
    def n_unknowns(self) -> int:
        """Number of RWG basis functions: the size of the impedance matrix."""
        return int(self.edges.total_number_of_edges)


@dataclass(frozen=True)
class PortPlacement:
    """Where the solver puts a port: one RWG edge."""

    name: str
    edge_index: int
    endpoints: np.ndarray   # (2, 3) m
    direction: np.ndarray   # (3,) unit vector: direction of positive current

    @property
    def midpoint(self) -> np.ndarray:
        return self.endpoints.mean(axis=0)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.endpoints[1] - self.endpoints[0]))


def port_spec(port: PortDef):
    """The solver's specification of `port` (harmolab.utils.ports.DeltaGapEdge)."""
    from harmolab.utils.ports import DeltaGapEdge
    return DeltaGapEdge(port.name, point=port.point, direction=port.direction)


def locate_port(solver_mesh: SolverMesh, port: PortDef) -> PortPlacement:
    """The edge the solver will feed for `port`, or PortPlacementError."""
    from harmolab.utils.ports import PortDefinitionError

    try:
        placed = port_spec(port).resolve(solver_mesh.points, solver_mesh.triangles,
                                         solver_mesh.edges)
    except PortDefinitionError as error:
        raise PortPlacementError(str(error)) from error
    index = int(placed.edge_indices[0])
    p = solver_mesh.points.points
    endpoints = np.array([p[:, solver_mesh.edges.first_points[index]],
                          p[:, solver_mesh.edges.second_points[index]]])
    return PortPlacement(name=port.name, edge_index=index, endpoints=endpoints,
                         direction=np.asarray(placed.direction, dtype=float))


def check_ports(solver_mesh: SolverMesh, ports: list[PortDef]) -> list[PortPlacement]:
    """Place every port, as the solver does before a run: each one finds an
    edge, and no two ports share one. Raises PortPlacementError otherwise."""
    placements = [locate_port(solver_mesh, port) for port in ports]
    taken: dict[int, str] = {}
    for placement in placements:
        other = taken.setdefault(placement.edge_index, placement.name)
        if other != placement.name:
            raise PortPlacementError(
                f"Ports '{other}' and '{placement.name}' are on the same mesh edge: "
                f"move one of them.")
    return placements


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PortOutcome:
    """The result at one port (harmolab.utils.ports.PortResult, plus S11)."""

    name: str
    voltage: complex          # V
    current: complex          # A
    impedance: complex        # Ohm, Z_in = v / i (active impedance with several ports)
    power: float              # W, 1/2 Re(v i*)
    reactive_power: float     # var, 1/2 Im(v i*)
    s11: complex              # (Z_in - Z0) / (Z_in + Z0)

    @property
    def s11_db(self) -> float:
        magnitude = abs(self.s11)
        return 20 * math.log10(magnitude) if magnitude > 0 else -math.inf


def reflection_coefficient(impedance: complex, reference_impedance: float) -> complex:
    """S11 = (Z - Z0) / (Z + Z0), as harmolab.utils.frequency_sweep computes it."""
    if not (math.isfinite(impedance.real) and math.isfinite(impedance.imag)):
        return complex(1.0, 0.0)  # open circuit
    return (impedance - reference_impedance) / (impedance + reference_impedance)


@dataclass(frozen=True)
class Run:
    """A run folder, as read from its run.json."""

    path: Path
    status: str                 # RUNNING, COMPLETED, FAILED or STOPPED
    started: str
    finished: str | None
    inputs: dict                # {"mesh": ..., "ports": [...], "study": {...}}
    solver: dict | None         # {"package", "version", "git_commit", "git_dirty"}
    error: str | None
    frequency: float | None
    n_unknowns: int | None
    n_triangles: int | None
    ports: tuple[PortOutcome, ...]
    duration_s: float | None
    far_field: dict | None = None   # radiated_power, max_directivity, theta/phi_max_deg

    @property
    def id(self) -> str:
        return self.path.name

    def matches(self, project: Project) -> bool:
        """True if the run was computed from the current mesh, ports and study."""
        return self.inputs == run_inputs(project)

    def surface_current(self) -> np.ndarray:
        """|J| per triangle (A/m), in the order of the mesh triangles."""
        file = self.path / CURRENT_FILENAME
        try:
            density = np.load(file, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise SimulationError(f"Cannot read {file}: {error}") from error
        if density.ndim != 1 or (self.n_triangles is not None and density.size != self.n_triangles):
            raise SimulationError(f"{file} does not hold one value per triangle")
        return density

    @property
    def accepted_power(self) -> float:
        """P_in summed over the ports (W): the power the antenna accepts."""
        return float(sum(port.power for port in self.ports))

    def far_field_pattern(self):
        """The far field (harmolab.efield.far_field.FarFieldPattern) of far_field.npz."""
        from harmolab.efield.far_field import FarFieldPattern

        file = self.path / FAR_FIELD_FILENAME
        try:
            return FarFieldPattern.load(file)
        except (OSError, ValueError, KeyError) as error:
            raise SimulationError(f"Cannot read {file}: {error}") from error


def run_inputs(project: Project) -> dict:
    """What a run of `project` is computed from, in the form stored in run.json."""
    mesh = project.data.mesh
    return {
        "mesh": None if mesh is None else {"path": mesh.path, "size": mesh.size,
                                           "sha256": mesh.sha256},
        "ports": [port_to_dict(port) for port in project.ports],
        "study": study_to_dict(project.study),
    }


# ---------------------------------------------------------------------------
# Preparing and executing a run
# ---------------------------------------------------------------------------

def prepare_run(project: Project) -> Path:
    """Check that `project` can be simulated and create its run folder.

    The folder gets a run.json with status "running" and a copy of the
    inputs: the run computes that copy, so changing the project while it runs
    does not change the run. Returns the folder; execute it with
    `execute_run` (or the run_worker process).
    """
    if project.data.mesh is None:
        raise SimulationError("The project has no mesh: import one first.")
    if not project.ports:
        raise SimulationError("The project has no port: add one first.")
    if project.study is None:
        raise SimulationError("The study is not set up: give the frequency first.")

    runs = project.runs_dir
    try:
        runs.mkdir(exist_ok=True)
        run_dir = _new_run_folder(runs)
        _write_run(run_dir, {
            "run_format_version": RUN_FORMAT_VERSION,
            "status": RUNNING,
            "started": _now_iso(),
            "finished": None,
            "duration_s": None,
            "solver": None,
            "inputs": run_inputs(project),
            "error": None,
            "results": None,
        })
    except OSError as error:
        raise SimulationError(f"Cannot create a run folder in {runs}: {error}") from error
    return run_dir


def execute_run(run_dir: Path | str) -> Run:
    """Run the solver on the inputs of `run_dir` and record the outcome.

    Everything the solver prints goes to the console and to solver.log. On
    success run.json gets status "completed" and the results; on failure,
    status "failed" and the message, and the exception is raised again.
    """
    run_dir = Path(run_dir).resolve()
    record = _read_run_json(run_dir)
    started = time.perf_counter()
    try:
        with _tee_output(run_dir / LOG_FILENAME):
            record["solver"] = solver_info()
            results = _solve(run_dir, record["inputs"])
    except BaseException as error:
        record.update(status=FAILED, finished=_now_iso(),
                      duration_s=round(time.perf_counter() - started, 3),
                      error=f"{type(error).__name__}: {error}")
        with contextlib.suppress(OSError):
            _write_run(run_dir, record)
        raise
    record.update(status=COMPLETED, finished=_now_iso(),
                  duration_s=round(time.perf_counter() - started, 3), results=results)
    _write_run(run_dir, record)
    return load_run(run_dir)


def _solve(run_dir: Path, inputs: dict) -> dict:
    """One call to radiation_algorithm with the files of the run folder."""
    from harmolab.src.radiation_algorithm.radiation_algorithm import radiation_algorithm
    from interface.core.project import _parse_ports, _parse_study

    project_dir = run_dir.parent.parent
    if not (project_dir / PROJECT_FILENAME).is_file():
        raise SimulationError(f"{run_dir} is not inside a project's {RUNS_DIR}/ folder")
    mesh = inputs["mesh"]
    mesh_file = project_dir / mesh["path"]
    if _sha256_of_file(mesh_file) != mesh["sha256"]:
        raise SimulationError(
            f"{mesh['path']} changed since the run was prepared: run the simulation again.")
    ports = _parse_ports(inputs["ports"])
    study = _parse_study(inputs["study"])

    path = solver_paths(run_dir, mesh_file)
    print(f"HarmoLab run {run_dir.name}: {study.type} at {format_frequency(study.frequency)}, "
          f"{len(ports)} port(s), mesh {mesh['path']}")
    result = radiation_algorithm(path, study.frequency, [port_spec(p) for p in ports],
                                 [p.voltage for p in ports], show=False)

    density = np.asarray(result.surface_current_density, dtype=float).reshape(-1)
    np.save(run_dir / CURRENT_FILENAME, density, allow_pickle=False)

    # Far field, from the currents just written (radiation pattern, directivity).
    from harmolab.efield.far_field import far_field_pattern
    pattern = far_field_pattern(path)
    pattern.save(run_dir / FAR_FIELD_FILENAME)
    d_max, theta_max, phi_max = pattern.max_directivity()
    p_in = sum(float(r.power) for r in result.ports)
    print(f"Far field: P_rad = {pattern.radiated_power:.6e} W (P_in = {p_in:.6e} W), "
          f"D_max = {10 * math.log10(d_max):.2f} dBi at theta = {math.degrees(theta_max):.0f} deg, "
          f"phi = {math.degrees(phi_max):.0f} deg")

    outcomes = []
    for r in result.ports:
        s11 = reflection_coefficient(complex(r.impedance), study.reference_impedance)
        outcomes.append({
            "name": r.name,
            "voltage": _complex_to_json(r.voltage),
            "current": _complex_to_json(r.current),
            "impedance": _complex_to_json(r.impedance),
            "power": _float_to_json(r.power),
            "reactive_power": _float_to_json(r.reactive_power),
            "s11": _complex_to_json(s11),
        })
    return {
        "frequency": float(result.frequency),
        "n_unknowns": int(np.asarray(result.current).size),
        "n_triangles": int(density.size),
        "ports": outcomes,
        "far_field": {
            "radiated_power": _float_to_json(pattern.radiated_power),
            "max_directivity": _float_to_json(d_max),
            "theta_max_deg": round(math.degrees(theta_max), 6),
            "phi_max_deg": round(math.degrees(phi_max), 6),
        },
    }


def solver_paths(run_dir: Path, mesh_file: Path) -> SimpleNamespace:
    """The `path` namespace radiation_algorithm takes (as setup_save_file_paths
    gives), with every file in the run folder. Only the mesh is read from
    elsewhere: the copy in the project's meshes/ folder."""
    def file(suffix: str) -> str:
        return str(run_dir / f"{SOLVER_FILES_NAME}{suffix}.mat")
    return SimpleNamespace(
        name=SOLVER_FILES_NAME,
        msh=str(mesh_file),
        mat=file(""),
        mat_mesh1=file("_mesh1"),
        mat_mesh2=file("_mesh2"),
        mat_impedance=file("_impedance"),
        mat_current=file("_current"),
    )


def mark_stopped(run_dir: Path | str, reason: str = "Stopped by the user.") -> None:
    """Record that a run was stopped before the end (its process was killed)."""
    run_dir = Path(run_dir)
    record = _read_run_json(run_dir)
    if record.get("status") == RUNNING:
        record.update(status=STOPPED, finished=_now_iso(), error=reason)
        _write_run(run_dir, record)


# ---------------------------------------------------------------------------
# Reading runs
# ---------------------------------------------------------------------------

def load_run(run_dir: Path | str) -> Run:
    """Read a run folder. Raises SimulationError if run.json is unreadable."""
    run_dir = Path(run_dir).resolve()
    raw = _read_run_json(run_dir)
    try:
        if raw.get("run_format_version") != RUN_FORMAT_VERSION:
            raise SimulationError(
                f"{run_dir / RUN_FILENAME}: unknown run_format_version "
                f"{raw.get('run_format_version')!r}")
        results = raw.get("results") or {}
        ports = tuple(PortOutcome(
            name=p["name"],
            voltage=_complex_from_json(p["voltage"]),
            current=_complex_from_json(p["current"]),
            impedance=_complex_from_json(p["impedance"]),
            power=_float_from_json(p["power"]),
            reactive_power=_float_from_json(p["reactive_power"]),
            s11=_complex_from_json(p["s11"]),
        ) for p in results.get("ports", []))
        return Run(
            path=run_dir,
            status=raw["status"],
            started=raw["started"],
            finished=raw.get("finished"),
            inputs=raw["inputs"],
            solver=raw.get("solver"),
            error=raw.get("error"),
            frequency=results.get("frequency"),
            n_unknowns=results.get("n_unknowns"),
            n_triangles=results.get("n_triangles"),
            ports=ports,
            duration_s=raw.get("duration_s"),
            far_field=results.get("far_field"),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SimulationError(f"{run_dir / RUN_FILENAME} is damaged: {error!r}") from error


def list_runs(project: Project) -> list[Path]:
    """The run folders of `project`, oldest first (their names sort by date)."""
    runs = project.runs_dir
    if not runs.is_dir():
        return []
    return sorted(p for p in runs.iterdir() if (p / RUN_FILENAME).is_file())


def latest_completed_run(project: Project) -> Run | None:
    """The most recent run that completed, or None. Unreadable runs are skipped."""
    for run_dir in reversed(list_runs(project)):
        try:
            run = load_run(run_dir)
        except SimulationError:
            continue
        if run.status == COMPLETED:
            return run
    return None


# ---------------------------------------------------------------------------
# Solver identity
# ---------------------------------------------------------------------------

def solver_info() -> dict[str, Any]:
    """Version of harmolab, and its git commit when it runs from a clone.

    A result is reproducible only with the code that computed it: an editable
    install (pip install -e .) runs the working tree, so the commit and
    whether the tree had uncommitted changes are recorded too.
    """
    from importlib import metadata

    import harmolab

    try:
        version = metadata.version("harmolab")
    except metadata.PackageNotFoundError:
        version = None
    commit, dirty = None, None
    source = Path(list(harmolab.__path__)[0]).resolve().parent
    if (source / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                                    capture_output=True, text=True, timeout=10,
                                    check=True).stdout.strip() or None
            status = subprocess.run(["git", "-C", str(source), "status", "--porcelain",
                                     "--untracked-files=no", "--", "harmolab"],
                                    capture_output=True, text=True, timeout=10, check=True)
            dirty = bool(status.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            commit, dirty = None, None
    return {"package": "harmolab", "version": version, "git_commit": commit, "git_dirty": dirty}


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _new_run_folder(runs: Path) -> Path:
    """runs/<date>_<time>, with _2, _3, ... if two runs start in the same second."""
    stem = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    n = 1
    while True:
        candidate = runs / (stem if n == 1 else f"{stem}_{n}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            n += 1


def _read_run_json(run_dir: Path) -> dict:
    file = run_dir / RUN_FILENAME
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SimulationError(f"Cannot read {file}: {error}") from error
    if not isinstance(raw, dict):
        raise SimulationError(f"{file}: the top level must be a JSON object")
    return raw


def _write_run(run_dir: Path, record: dict) -> None:
    """Write run.json atomically (temp file in the same folder, then replace)."""
    target = run_dir / RUN_FILENAME
    fd, tmp = tempfile.mkstemp(prefix=RUN_FILENAME + ".", suffix=".tmp", dir=run_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise SimulationError(f"Cannot read the mesh {path}: {error}") from error
    return digest.hexdigest()


def _float_to_json(value: float) -> float | None:
    """JSON has no inf / nan: they are written as null."""
    value = float(value)
    return value if math.isfinite(value) else None


def _float_from_json(value) -> float:
    return math.nan if value is None else float(value)


def _complex_to_json(value: complex) -> dict:
    value = complex(value)
    return {"re": _float_to_json(value.real), "im": _float_to_json(value.imag)}


def _complex_from_json(value: dict) -> complex:
    re, im = value["re"], value["im"]
    if re is None or im is None:
        return complex(math.inf, 0.0)
    return complex(float(re), float(im))


class _Tee:
    """A text stream that writes to the original stream and to a log file."""

    def __init__(self, stream, log):
        self._stream, self._log = stream, log
        self.encoding = getattr(stream, "encoding", None) or "utf-8"

    def write(self, text: str) -> int:
        self._log.write(text)
        if self._stream is not None:
            try:
                self._stream.write(text)
            except UnicodeEncodeError:
                self._stream.write(text.encode(self.encoding, "replace").decode(self.encoding))
        return len(text)

    def flush(self) -> None:
        self._log.flush()
        if self._stream is not None:
            self._stream.flush()

    def isatty(self) -> bool:
        return False


@contextlib.contextmanager
def _tee_output(log_path: Path):
    """Copy stdout and stderr (prints, warnings) to `log_path` for the block.

    A failure is written to the log with its traceback before it propagates.
    """
    with log_path.open("a", encoding="utf-8", newline="\n") as log:
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(out, log), _Tee(err, log)
        try:
            yield
        except BaseException:
            log.write(traceback.format_exc())
            raise
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = out, err
