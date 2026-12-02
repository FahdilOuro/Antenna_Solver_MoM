"""On-disk project model: create, open, import a mesh, define ports and the study, save.

A "project" is a directory containing `project.json`, a `meshes/` folder and a
`runs/` folder. The file follows the v2 schema documented in
`interface/README.md`, which is the specification: every rule checked below is
listed there, in the same order ("Opening a project"). This module is the
single entry point for reading and writing that file. The runs (results) are
written by interface/core/simulation.py.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from interface.core.mesh_model import MeshImportError, SurfaceMesh, load_msh

# Current on-disk format version. Any change of the fields or of their meaning
# means +1 (README, "Versioning").
FORMAT_VERSION = 2

# Name of the metadata file inside each project directory.
PROJECT_FILENAME = "project.json"

# Folder (inside the project) that holds the copies of the imported meshes.
MESH_DIR = "meshes"

# Folder (inside the project) that holds one sub-folder per simulation run.
RUNS_DIR = "runs"

# Sub-directories created inside a new project directory. Other folders come
# with their milestones, and with a new format version.
PROJECT_SUBDIRS = (MESH_DIR, RUNS_DIR)

# Only accepted value of `units`.
UNITS = "SI"

# Only port type of version 2: harmolab.utils.ports.DeltaGapEdge.
PORT_TYPE_DELTA_GAP_EDGE = "delta_gap_edge"
# Only study type of version 2: radiation at one frequency (radiation_algorithm).
STUDY_TYPE_RADIATION = "radiation"

# Keys of project.json, of its `mesh` object, of each port and of the study,
# in the order they are written.
_TOP_KEYS_V1 = ("format_version", "name", "created", "modified", "units", "mesh")
_TOP_KEYS = _TOP_KEYS_V1 + ("ports", "study")
_MESH_KEYS = ("path", "size", "sha256")
_PORT_KEYS = ("name", "type", "point", "direction", "amplitude", "phase_deg")
_STUDY_KEYS = ("type", "frequency", "reference_impedance")

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
# ISO 8601, to the second, with an explicit UTC offset: 2026-11-17T14:32:11+01:00
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}")


class ProjectError(Exception):
    """Any project-related failure: I/O, format, integrity."""


# ---------------------------------------------------------------------------
# Data model — pure, JSON-serialisable
# ---------------------------------------------------------------------------

@dataclass
class MeshInfo:
    """Reference to the imported mesh file.

    `path` is POSIX-style and relative to the directory containing
    `project.json`. Never store an absolute path here: it breaks the moment
    the project is copied, zipped, or shared with a colleague.
    """

    path: str     # POSIX-style, relative to the project dir, under meshes/
    size: int     # file size in bytes, for the integrity check
    sha256: str   # hex digest of the file, for the integrity check


@dataclass(frozen=True)
class PortDef:
    """A delta-gap port on one RWG edge, and the voltage source that feeds it.

    Geometry as in harmolab.utils.ports.DeltaGapEdge: the solver takes, among
    the mesh edges lying across `direction`, the one whose middle is nearest
    to `point`. The source is the phasor amplitude * exp(j phase) (peak value,
    the solver's convention: P = 1/2 Re(v i*)).
    """

    name: str
    point: tuple[float, float, float]      # m
    direction: tuple[float, float, float]  # direction of positive current, any length
    amplitude: float = 1.0                 # V, peak, > 0
    phase_deg: float = 0.0                 # degrees
    type: str = PORT_TYPE_DELTA_GAP_EDGE

    @property
    def voltage(self) -> complex:
        """The source voltage as a complex number (V)."""
        phase = math.radians(self.phase_deg)
        return complex(self.amplitude * math.cos(phase), self.amplitude * math.sin(phase))


@dataclass(frozen=True)
class StudyDef:
    """What to compute: the radiation (transmitting) problem at one frequency."""

    frequency: float                    # Hz, > 0
    reference_impedance: float = 50.0   # Ohm, > 0: Z0 of the reflection coefficient S11
    type: str = STUDY_TYPE_RADIATION


@dataclass
class ProjectData:
    """Exact contents of `project.json` for the current FORMAT_VERSION.

    This is plain data: no behaviour, no filesystem access. The `Project`
    class wraps it with a directory handle.
    """

    format_version: int
    name: str
    created: str   # ISO 8601 timestamp with UTC offset
    modified: str  # ISO 8601 timestamp with UTC offset
    units: str     # always "SI"
    mesh: MeshInfo | None = None  # None until a mesh is imported
    ports: list[PortDef] = dataclasses.field(default_factory=list)
    study: StudyDef | None = None  # None until the study is set up


# ---------------------------------------------------------------------------
# Filesystem handle
# ---------------------------------------------------------------------------

class Project:
    """A project directory on disk.

    Obtain instances via `Project.create()` (new project) or
    `Project.open()` (existing project). Do not call `__init__` directly.
    """

    def __init__(self, path: Path, data: ProjectData,
                 surface_mesh: SurfaceMesh | None = None,
                 warnings: list[str] | None = None,
                 migrated_from: int | None = None) -> None:
        self._path = Path(path).resolve()
        self._data = data
        self._surface_mesh = surface_mesh
        self._warnings = list(warnings or [])
        self._migrated_from = migrated_from

    # -- accessors -----------------------------------------------------------

    @property
    def path(self) -> Path:
        """Absolute path to the project directory."""
        return self._path

    @property
    def name(self) -> str:
        """Project name, as stored in `project.json`."""
        return self._data.name

    @property
    def data(self) -> ProjectData:
        """The project's metadata.

        This is the object itself, not a copy: a change made to it is written
        to disk by the next `save()`.
        """
        return self._data

    @property
    def project_file(self) -> Path:
        """Absolute path to the `project.json` file."""
        return self._path / PROJECT_FILENAME

    @property
    def mesh_file(self) -> Path | None:
        """Absolute path to the mesh file, or None if the project has no mesh."""
        if self._data.mesh is None:
            return None
        return self._path / self._data.mesh.path

    @property
    def surface_mesh(self) -> SurfaceMesh | None:
        """The mesh read by `open()` (so the caller need not read it again)."""
        return self._surface_mesh

    @property
    def warnings(self) -> list[str]:
        """Problems found by `open()` that did not prevent opening.

        This module does not print anything (it must work without a GUI): the
        caller shows these messages, e.g. in the console of the main window.
        """
        return list(self._warnings)

    @property
    def migrated_from(self) -> int | None:
        """Format version of the file read by `open()`, if older than FORMAT_VERSION.

        The file is converted in memory only; it is written in the current
        format at the next save (the next change), never by `open()`.
        """
        return self._migrated_from

    @property
    def runs_dir(self) -> Path:
        """Absolute path to the `runs/` folder (it may not exist yet)."""
        return self._path / RUNS_DIR

    @property
    def ports(self) -> list[PortDef]:
        """The ports, in the order of `project.json` (a copy of the list)."""
        return list(self._data.ports)

    @property
    def study(self) -> StudyDef | None:
        """The study, or None if it has not been set up."""
        return self._data.study

    def port(self, name: str) -> PortDef:
        """The port called `name` (KeyError if there is none)."""
        for port in self._data.ports:
            if port.name == name:
                return port
        raise KeyError(name)

    # -- constructors --------------------------------------------------------

    @classmethod
    def create(cls, directory: Path | str, name: str) -> Project:
        """Create a fresh project at `directory`.

        - If `directory` does not exist, it is created (parents included).
        - If it exists but is not empty, this raises `ProjectError`.
        - `meshes/` and `project.json` are written before returning.
        - If anything fails half-way, what was created is removed again.
        """
        directory = Path(directory).resolve()
        if not isinstance(name, str) or not name.strip():
            raise ProjectError("Project name cannot be empty")
        name = name.strip()

        _check_creatable(directory)
        existed = directory.exists()

        now = _now_iso()
        data = ProjectData(
            format_version=FORMAT_VERSION,
            name=name,
            created=now,
            modified=now,
            units=UNITS,
            mesh=None,
        )
        try:
            try:
                # exist_ok=True: the directory may already exist, empty
                # (_check_creatable has verified that).
                directory.mkdir(parents=True, exist_ok=True)
                for sub in PROJECT_SUBDIRS:
                    (directory / sub).mkdir()
            except OSError as exc:
                raise ProjectError(f"Cannot create the project in {directory}: {exc}") from exc
            project = cls(directory, data)
            project.save()  # persists project.json atomically
        except BaseException:
            _undo_create(directory, existed)
            raise
        return project

    @classmethod
    def open(cls, directory: Path | str) -> Project:
        """Read `project.json` from `directory` and return a Project handle.

        Opening never writes anything. Raises `ProjectError` for every refusal
        listed in interface/README.md ("Opening a project"). A mesh file that
        differs from its recorded size / SHA-256 does not prevent opening: it
        is reported in `project.warnings`.
        """
        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise ProjectError(f"Not a directory: {directory}")

        # 1. File present, UTF-8, valid JSON ("utf-8-sig" also accepts the
        #    byte-order mark that some Windows editors add).
        project_file = directory / PROJECT_FILENAME
        if not project_file.is_file():
            raise ProjectError(f"Missing {PROJECT_FILENAME} in {directory}")
        try:
            text = project_file.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise ProjectError(f"Error reading {PROJECT_FILENAME}: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise ProjectError(f"{PROJECT_FILENAME} is not UTF-8 text: {exc}") from exc
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProjectError(f"Invalid JSON in {PROJECT_FILENAME}: {exc}") from exc

        # 1 (top level) to 6: structure, version, keys, types (older formats
        # are converted in memory).
        data, migrated_from = _parse_data(raw)

        surface_mesh = None
        warnings: list[str] = []
        if data.mesh is not None:
            # 7. Path rules, file present.
            mesh_file = _resolve_mesh_path(directory, data.mesh.path)
            # 8. Readable mesh.
            try:
                surface_mesh = load_msh(mesh_file)
            except MeshImportError as exc:
                raise ProjectError(f"The mesh of the project cannot be read: {exc}") from exc
            # Warning only: file changed outside the application.
            try:
                warnings += _integrity_warnings(mesh_file, data.mesh)
            except OSError as exc:
                raise ProjectError(f"Error reading {data.mesh.path}: {exc}") from exc

        return cls(directory, data, surface_mesh=surface_mesh, warnings=warnings,
                   migrated_from=migrated_from)

    # -- mesh ----------------------------------------------------------------

    def import_mesh(self, source: Path | str) -> SurfaceMesh:
        """Copy a .msh file into `meshes/`, make it the project's mesh, save.

        Follows README "Importing a mesh":
        - the source is read first; if it is not a valid mesh, nothing changes;
        - the file is copied into `meshes/` under its own name; a file of the
          same name is reused if it has the same SHA-256, otherwise the copy
          gets a suffix (`plate_2.msh`, ...); an existing file is never
          overwritten;
        - `mesh.size` / `mesh.sha256` are computed from the copy;
        - the previous mesh file stays in `meshes/`.

        Re-importing the project's own (modified) mesh file is how the user
        accepts a change made outside the application: the file is reused,
        its new size / SHA-256 are recorded and the warning disappears.

        If anything fails, the project is as before, in memory and on disk.
        Returns the mesh, with `source` set to the copy inside the project.
        """
        source = Path(source).resolve()
        # 1. Read the source first: an invalid file changes nothing.
        try:
            surface_mesh = load_msh(source)
        except MeshImportError as exc:
            raise ProjectError(f"Cannot import {source.name}: {exc}") from exc

        # 2. Copy (or reuse) it in meshes/, then measure the copy.
        mesh_dir = self._path / MESH_DIR
        try:
            mesh_dir.mkdir(exist_ok=True)  # in case it was deleted by hand
            target, copied = _place_mesh_copy(source, _sha256_of_file(source), mesh_dir)
            info = MeshInfo(
                # Built with "/" on purpose: str(Path) would give "meshes\x.msh"
                # on Windows, which open() refuses.
                path=f"{MESH_DIR}/{target.name}",
                size=target.stat().st_size,
                sha256=_sha256_of_file(target),
            )
        except OSError as exc:
            raise ProjectError(f"Cannot copy {source.name} into the project: {exc}") from exc

        # 3. Record it and save, as one transaction.
        previous = self._data.mesh
        self._data.mesh = info
        try:
            self.save()
        except BaseException:
            self._data.mesh = previous
            if copied:
                target.unlink(missing_ok=True)
            raise

        self._surface_mesh = dataclasses.replace(surface_mesh, source=target)
        self._warnings = []  # a "mesh changed outside" warning no longer applies
        return self._surface_mesh

    # -- ports and study -----------------------------------------------------

    def add_port(self, port: PortDef) -> None:
        """Append a port and save. Its name must not be taken."""
        self._edit(lambda data: data.ports.append(port))

    def replace_port(self, name: str, port: PortDef) -> None:
        """Replace the port called `name` (in place, same position) and save.

        `port` may have another name, as long as no other port has it.
        """
        def change(data: ProjectData) -> None:
            names = [p.name for p in data.ports]
            if name not in names:
                raise ProjectError(f"No port named {name!r}")
            data.ports[names.index(name)] = port
        self._edit(change)

    def remove_port(self, name: str) -> None:
        """Remove the port called `name` and save."""
        def change(data: ProjectData) -> None:
            if not any(p.name == name for p in data.ports):
                raise ProjectError(f"No port named {name!r}")
            data.ports = [p for p in data.ports if p.name != name]
        self._edit(change)

    def set_study(self, study: StudyDef | None) -> None:
        """Set (or, with None, remove) the study and save."""
        def change(data: ProjectData) -> None:
            data.study = study
        self._edit(change)

    def _edit(self, change) -> None:
        """Apply `change(data)` to a copy, check it with the rules used to open
        a file, then make it the project's data and save.

        If the check or the save fails, the project is as before, in memory
        and on disk.
        """
        new = copy.deepcopy(self._data)
        change(new)
        payload = _data_to_dict(new)
        # The same checks as open(): what is saved can always be opened again.
        _parse_ports(payload["ports"])
        _parse_study(payload["study"])
        previous, self._data = self._data, new
        try:
            self.save()
        except BaseException:
            self._data = previous
            raise

    # -- persistence ---------------------------------------------------------

    def save(self) -> None:
        """Atomically rewrite `project.json` from the in-memory data.

        `modified` is set to now. The previous file (if any) is replaced
        atomically: if the process dies mid-write, the old file is intact.
        If the write fails, the in-memory `modified` is left unchanged.
        """
        now = _now_iso()
        payload = _data_to_dict(self._data)
        payload["modified"] = now
        try:
            _atomic_write_json(self.project_file, payload)
        except OSError as exc:
            raise ProjectError(f"Failed to write {PROJECT_FILENAME}: {exc}") from exc
        self._data.modified = now


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _check_creatable(directory: Path) -> None:
    """Refuse to create a project where it would overwrite existing content."""
    if directory.exists() and not directory.is_dir():
        raise ProjectError(f"{directory} exists but is not a directory")
    if directory.is_dir() and any(directory.iterdir()):
        raise ProjectError(f"Refusing to create a project in a non-empty directory: {directory}")


def _undo_create(directory: Path, existed: bool) -> None:
    """Remove what a failed `create()` left behind, and nothing else."""
    if not existed:
        # The directory is new, so everything in it was created by create().
        shutil.rmtree(directory, ignore_errors=True)
        return
    # The directory existed and was empty: remove only what create() adds.
    for sub in PROJECT_SUBDIRS:
        shutil.rmtree(directory / sub, ignore_errors=True)
    try:
        (directory / PROJECT_FILENAME).unlink(missing_ok=True)
    except OSError:
        pass


def _now_iso() -> str:
    """Local time with an explicit UTC offset, ISO 8601, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _check_keys(obj: dict, expected: tuple[str, ...], where: str,
                version: int = FORMAT_VERSION) -> None:
    """Refuse a missing key or an unknown key (README, refusal 5)."""
    missing = [key for key in expected if key not in obj]
    if missing:
        raise ProjectError(f"{where}: missing required field(s): {', '.join(missing)}")
    unknown = sorted(set(obj) - set(expected))
    if unknown:
        raise ProjectError(
            f"{where}: unknown field(s): {', '.join(unknown)} "
            f"(not part of format version {version}; the file may be damaged)")


def _is_int(value: Any) -> bool:
    """True for a JSON integer. bool is excluded: in Python, True is an int."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """True for a finite JSON number (integer or not). bool is excluded.

    json.loads accepts NaN and Infinity, which are not JSON: they are refused here.
    """
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _vector3(value: Any, where: str) -> tuple[float, float, float]:
    if not (isinstance(value, list) and len(value) == 3 and all(_is_number(x) for x in value)):
        raise ProjectError(f"{where} must be a list of 3 finite numbers, got {value!r}")
    return tuple(float(x) for x in value)


def _positive(value: Any, where: str) -> float:
    if not _is_number(value) or value <= 0:
        raise ProjectError(f"{where} must be a finite number > 0, got {value!r}")
    return float(value)


def _parse_ports(raw: Any) -> list[PortDef]:
    """Check the `ports` list (README, "Ports") and convert it into PortDef."""
    if not isinstance(raw, list):
        raise ProjectError(f"ports must be a list, got {raw!r}")
    ports, names = [], set()
    for i, item in enumerate(raw):
        where = f"ports[{i}]"
        if not isinstance(item, dict):
            raise ProjectError(f"{where} must be an object, got {item!r}")
        _check_keys(item, _PORT_KEYS, where)
        name = item["name"]
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ProjectError(
                f"{where}.name must be a non-empty string without surrounding spaces, got {name!r}")
        if name in names:
            raise ProjectError(f"Two ports are named {name!r}: port names must be unique")
        names.add(name)
        if item["type"] != PORT_TYPE_DELTA_GAP_EDGE:
            raise ProjectError(
                f"{where}.type must be {PORT_TYPE_DELTA_GAP_EDGE!r} in format version "
                f"{FORMAT_VERSION}, got {item['type']!r}")
        point = _vector3(item["point"], f"{where}.point")
        direction = _vector3(item["direction"], f"{where}.direction")
        if not any(direction):
            raise ProjectError(f"{where}.direction must not be the zero vector")
        amplitude = _positive(item["amplitude"], f"{where}.amplitude")
        if not _is_number(item["phase_deg"]):
            raise ProjectError(f"{where}.phase_deg must be a finite number, got {item['phase_deg']!r}")
        ports.append(PortDef(name=name, point=point, direction=direction, amplitude=amplitude,
                             phase_deg=float(item["phase_deg"]), type=item["type"]))
    return ports


def _parse_study(raw: Any) -> StudyDef | None:
    """Check the `study` object (README, "Study") and convert it into a StudyDef."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProjectError(f"study must be an object or null, got {raw!r}")
    _check_keys(raw, _STUDY_KEYS, "study")
    if raw["type"] != STUDY_TYPE_RADIATION:
        raise ProjectError(
            f"study.type must be {STUDY_TYPE_RADIATION!r} in format version {FORMAT_VERSION}, "
            f"got {raw['type']!r}")
    return StudyDef(frequency=_positive(raw["frequency"], "study.frequency"),
                    reference_impedance=_positive(raw["reference_impedance"],
                                                  "study.reference_impedance"),
                    type=raw["type"])


def _migrate_1_to_2(raw: dict) -> dict:
    """Format 1 -> 2: a project of format 1 has no ports and no study."""
    return {**raw, "format_version": 2, "ports": [], "study": None}


def _check_timestamp(value: Any, key: str) -> None:
    if not isinstance(value, str) or not _TIMESTAMP_RE.fullmatch(value):
        raise ProjectError(
            f"{key} must be an ISO 8601 date and time with UTC offset, "
            f"e.g. 2026-11-17T14:32:11+01:00; got {value!r}")
    try:
        datetime.fromisoformat(value)  # rejects impossible dates (month 13, ...)
    except ValueError as exc:
        raise ProjectError(f"{key} is not a valid date: {value!r}") from exc


def _parse_data(raw: Any) -> tuple[ProjectData, int | None]:
    """Validate a decoded JSON value and convert it into a `ProjectData`.

    Checks 1 (top level) to 6 of README "Opening a project", in that order.
    A file of an older format is checked against the keys of its own version,
    then converted (README, "Versioning"). Returns (data, version of the file
    if it was converted, else None).
    """
    # 1. Top level is an object.
    if not isinstance(raw, dict):
        raise ProjectError(f"{PROJECT_FILENAME}: the top level must be a JSON object")

    # 2. format_version present and an integer.
    version = raw.get("format_version")
    if not _is_int(version):
        raise ProjectError(f"format_version must be an integer, got {version!r}")
    # 3. Newer than this application: refuse, and never rewrite the file.
    if version > FORMAT_VERSION:
        raise ProjectError(
            f"This project was created by a newer version of the application "
            f"(format_version {version}; this version reads up to {FORMAT_VERSION}). "
            f"Update the application to open it.")
    # 4. Below the first version.
    if version < 1:
        raise ProjectError(f"Invalid format_version {version} (versions start at 1)")

    # 5. Exactly the expected keys, at the top level and in `mesh`. An older
    #    file is checked with the keys of its version, then converted: one
    #    migration per version step.
    migrated_from = None
    if version == 1:
        _check_keys(raw, _TOP_KEYS_V1, PROJECT_FILENAME, version=1)
        raw = _migrate_1_to_2(raw)
        migrated_from = 1
    _check_keys(raw, _TOP_KEYS, PROJECT_FILENAME)
    mesh_raw = raw["mesh"]
    if mesh_raw is not None and not isinstance(mesh_raw, dict):
        raise ProjectError(f"mesh must be an object or null, got {mesh_raw!r}")
    if mesh_raw is not None:
        _check_keys(mesh_raw, _MESH_KEYS, "mesh")

    # 6. Types and rules of each value.
    name = raw["name"]
    if not isinstance(name, str) or not name.strip():
        raise ProjectError(f"name must be a non-empty string, got {name!r}")
    _check_timestamp(raw["created"], "created")
    _check_timestamp(raw["modified"], "modified")
    if raw["units"] != UNITS:
        raise ProjectError(f"units must be {UNITS!r} in format version 1, got {raw['units']!r}")

    mesh = None
    if mesh_raw is not None:
        path, size, sha256 = mesh_raw["path"], mesh_raw["size"], mesh_raw["sha256"]
        if not isinstance(path, str) or not path:
            raise ProjectError(f"mesh.path must be a non-empty string, got {path!r}")
        if not _is_int(size) or size < 0:
            raise ProjectError(f"mesh.size must be an integer >= 0, got {size!r}")
        if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
            raise ProjectError(
                f"mesh.sha256 must be 64 lowercase hexadecimal characters, got {sha256!r}")
        mesh = MeshInfo(path=path, size=size, sha256=sha256)

    ports = _parse_ports(raw["ports"])
    study = _parse_study(raw["study"])

    data = ProjectData(
        format_version=FORMAT_VERSION,
        name=name,
        created=raw["created"],
        modified=raw["modified"],
        units=raw["units"],
        mesh=mesh,
        ports=ports,
        study=study,
    )
    return data, migrated_from


def _resolve_mesh_path(directory: Path, rel: str) -> Path:
    """Check `mesh.path` against README "Mesh path" and return the file.

    Refusal 7: rule broken, or the file does not exist.
    """
    def refuse(reason: str) -> ProjectError:
        return ProjectError(f"mesh.path {rel!r} {reason}")

    if "\\" in rel:
        raise refuse("contains '\\': use '/' as separator")
    if rel.startswith("/") or re.match(r"[A-Za-z]:", rel):
        raise refuse("is absolute: it must be relative to the project directory")
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise refuse("contains an empty, '.' or '..' segment")
    if len(parts) < 2 or parts[0] != MESH_DIR:
        raise refuse(f"must point to a file under {MESH_DIR}/")

    mesh_file = (directory / rel).resolve()
    # A symbolic link could still lead outside the project.
    if not mesh_file.is_relative_to(directory / MESH_DIR):
        raise refuse("leads outside the project directory")
    if not mesh_file.is_file():
        raise refuse(f"does not exist in {directory}")
    return mesh_file


def _sha256_of_file(path: Path) -> str:
    """SHA-256 of a file, read by blocks (meshes can be large)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _place_mesh_copy(source: Path, source_sha256: str, mesh_dir: Path) -> tuple[Path, bool]:
    """Find where `source` goes in `mesh_dir`, copying it if needed.

    Returns (file in mesh_dir, True if a copy was made). Tries `name.msh`,
    then `name_2.msh`, `name_3.msh`, ...: a free name gets the copy; a taken
    name holding the same content (same SHA-256) is reused, which also covers
    a source that is already inside `mesh_dir`. A taken name with other
    content is never overwritten.
    """
    # "\" is a valid file-name character on Linux but not in mesh.path.
    name = source.name.replace("\\", "_")
    stem, suffix = Path(name).stem, Path(name).suffix
    n = 1
    while True:
        candidate = mesh_dir / (name if n == 1 else f"{stem}_{n}{suffix}")
        taken = candidate.exists() or candidate.is_symlink()  # a broken link is taken too
        if not taken:
            _atomic_copy(source, candidate)
            return candidate, True
        if (candidate.is_file() and not candidate.is_symlink()
                and _sha256_of_file(candidate) == source_sha256):
            return candidate, False
        n += 1


def _atomic_copy(source: Path, target: Path) -> None:
    """Copy `source` to `target` through a temp file in the target directory.

    An interrupted copy never leaves a truncated file under the final name.
    """
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, tmp_name)
        os.chmod(tmp_name, 0o644)  # see _atomic_write_json
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _integrity_warnings(mesh_file: Path, info: MeshInfo) -> list[str]:
    """Compare the mesh file with its recorded size, then SHA-256.

    The size is compared first because it is free; the SHA-256 is computed
    only if the size matches.
    """
    advice = ("It was changed outside the application; "
              "import it again to accept the new file.")
    size = mesh_file.stat().st_size
    if size != info.size:
        return [f"Mesh file {info.path}: {size} bytes, but the project recorded "
                f"{info.size} bytes. {advice}"]
    if _sha256_of_file(mesh_file) != info.sha256:
        return [f"Mesh file {info.path}: its SHA-256 differs from the one the "
                f"project recorded. {advice}"]
    return []


def _data_to_dict(data: ProjectData) -> dict[str, Any]:
    """Convert a `ProjectData` into a JSON-serialisable dict, in schema order."""
    payload = {
        "format_version": data.format_version,
        "name": data.name,
        "created": data.created,
        "modified": data.modified,
        "units": data.units,
        "mesh": None,
    }
    if data.mesh is not None:
        payload["mesh"] = {
            "path": data.mesh.path,
            "size": data.mesh.size,
            "sha256": data.mesh.sha256,
        }
    payload["ports"] = [port_to_dict(port) for port in data.ports]
    payload["study"] = study_to_dict(data.study)
    return payload


def port_to_dict(port: PortDef) -> dict[str, Any]:
    """A port as it is written in project.json (also used in the inputs of a run)."""
    return {
        "name": port.name,
        "type": port.type,
        "point": [float(x) for x in port.point],
        "direction": [float(x) for x in port.direction],
        "amplitude": float(port.amplitude),
        "phase_deg": float(port.phase_deg),
    }


def study_to_dict(study: StudyDef | None) -> dict[str, Any] | None:
    """The study as it is written in project.json (also used in the inputs of a run)."""
    if study is None:
        return None
    return {
        "type": study.type,
        "frequency": float(study.frequency),
        "reference_impedance": float(study.reference_impedance),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write `payload` to `path` atomically.

    Strategy: write to a temp file in the *same directory* (so `os.replace`
    stays on the same filesystem, which is what makes it atomic), fsync, then
    rename. If the process dies mid-write, the old file — if any — remains
    untouched. The temp file has a random name, so two saves never collide.
    """
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        # mkstemp creates the file readable by its owner only (0600 on
        # Linux/macOS); a project is meant to be shared, so use the usual 0644.
        # (On Windows this only clears the read-only flag.)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        # Never leave a stray temp file behind, even on Ctrl+C.
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
