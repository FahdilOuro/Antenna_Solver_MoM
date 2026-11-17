"""Tests of interface/core/project.py against the v1 spec (interface/README.md).

One test per rule of "Creating", "Opening" and "Saving a project". The mesh
tests use a real Gmsh file of the repository (data/gmsh_files/).
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from interface.core import project as project_module
from interface.core.project import FORMAT_VERSION, MeshInfo, Project, ProjectError

REPO = Path(__file__).resolve().parents[2]
SAMPLE_MESH = REPO / "data" / "gmsh_files" / "phase7_plate_baseline.msh"

TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}")


# ---------------------------------------------------------------- helpers

def valid_dict(**changes):
    """A valid v1 project.json content without mesh; `key=...` removes a key."""
    data = {
        "format_version": 1,
        "name": "Test",
        "created": "2026-11-17T14:32:11+01:00",
        "modified": "2026-11-17T15:07:42+01:00",
        "units": "SI",
        "mesh": None,
    }
    for key, value in changes.items():
        if value is ...:
            data.pop(key)
        else:
            data[key] = value
    return data


def write_project(directory: Path, content) -> Path:
    """Write a project.json (dict → JSON, str → text, bytes → as is)."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meshes").mkdir(exist_ok=True)
    target = directory / "project.json"
    if isinstance(content, dict):
        target.write_text(json.dumps(content), encoding="utf-8")
    elif isinstance(content, str):
        target.write_text(content, encoding="utf-8")
    else:
        target.write_bytes(content)
    return directory


def mesh_entry(path="meshes/plate.msh", size=1, sha256="a" * 64):
    return {"path": path, "size": size, "sha256": sha256}


@pytest.fixture
def project_with_mesh(tmp_path):
    """A valid project whose mesh is a copy of SAMPLE_MESH."""
    pytest.importorskip("gmsh")
    directory = tmp_path / "proj"
    write_project(directory, valid_dict())
    copy = directory / "meshes" / "plate.msh"
    shutil.copyfile(SAMPLE_MESH, copy)
    content = valid_dict(mesh=mesh_entry(
        size=copy.stat().st_size,
        sha256=hashlib.sha256(copy.read_bytes()).hexdigest(),
    ))
    write_project(directory, content)
    return directory


def refused(directory, match):
    with pytest.raises(ProjectError, match=match):
        Project.open(directory)


# ---------------------------------------------------------------- create

def test_create_writes_spec_layout(tmp_path):
    p = Project.create(tmp_path / "new" / "deep", "  Antenne é  ")
    assert sorted(x.name for x in p.path.iterdir()) == ["meshes", "project.json"]

    raw = json.loads(p.project_file.read_text(encoding="utf-8"))
    assert list(raw) == ["format_version", "name", "created", "modified", "units", "mesh"]
    assert raw["format_version"] == FORMAT_VERSION
    assert raw["name"] == "Antenne é"  # stripped
    assert raw["units"] == "SI"
    assert raw["mesh"] is None
    assert TIMESTAMP.fullmatch(raw["created"])
    assert raw["created"] == raw["modified"]


def test_create_accepts_existing_empty_directory(tmp_path):
    Project.create(tmp_path, "P")
    assert (tmp_path / "project.json").is_file()


@pytest.mark.parametrize("name", ["", "   ", None])
def test_create_refuses_empty_name(tmp_path, name):
    with pytest.raises(ProjectError, match="name"):
        Project.create(tmp_path / "p", name)
    assert not (tmp_path / "p").exists()


def test_create_refuses_non_empty_directory(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ProjectError, match="non-empty"):
        Project.create(tmp_path, "P")
    assert sorted(x.name for x in tmp_path.iterdir()) == ["notes.txt"]


def test_create_refuses_a_file(tmp_path):
    target = tmp_path / "file"
    target.write_text("x")
    with pytest.raises(ProjectError, match="not a directory"):
        Project.create(target, "P")


def test_create_failure_removes_new_directory(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(project_module, "_atomic_write_json", fail)
    with pytest.raises(ProjectError, match="disk full"):
        Project.create(tmp_path / "p", "P")
    assert not (tmp_path / "p").exists()


def test_create_failure_empties_existing_directory(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(project_module, "_atomic_write_json", fail)
    with pytest.raises(ProjectError):
        Project.create(tmp_path, "P")
    assert tmp_path.is_dir() and not any(tmp_path.iterdir())


# ---------------------------------------------------------------- save

def test_save_round_trip_and_format(tmp_path):
    p = Project.create(tmp_path / "p", "Antenne é")
    created = p.data.created
    p.data.name = "Renamed"
    p.save()

    text = p.project_file.read_text(encoding="utf-8")
    assert "Antenne" not in text and '"Renamed"' in text
    assert text.endswith("}\n") and "\r" not in text
    assert text.startswith('{\n  "format_version": 1,')  # 2-space indentation

    again = Project.open(tmp_path / "p")
    assert again.name == "Renamed"
    assert again.data.created == created
    assert again.warnings == []
    assert again.surface_mesh is None and again.mesh_file is None


def test_save_writes_accents_as_they_are(tmp_path):
    p = Project.create(tmp_path / "p", "Antenne é")
    assert "Antenne é" in p.project_file.read_text(encoding="utf-8")


def test_save_leaves_no_temp_file(tmp_path):
    p = Project.create(tmp_path / "p", "P")
    p.save()
    assert sorted(x.name for x in p.path.iterdir()) == ["meshes", "project.json"]


def test_failed_save_keeps_file_and_memory(tmp_path, monkeypatch):
    p = Project.create(tmp_path / "p", "P")
    before_text = p.project_file.read_text(encoding="utf-8")
    before_modified = p.data.modified

    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(project_module.os, "replace", fail)
    with pytest.raises(ProjectError, match="disk full"):
        p.save()
    assert p.project_file.read_text(encoding="utf-8") == before_text
    assert p.data.modified == before_modified
    assert sorted(x.name for x in p.path.iterdir()) == ["meshes", "project.json"]


# ---------------------------------------------------------------- open: refusals

def test_refuse_missing_directory(tmp_path):
    refused(tmp_path / "nothing", "Not a directory")


def test_refuse_missing_project_file(tmp_path):
    refused(tmp_path, "Missing project.json")


def test_refuse_not_utf8(tmp_path):
    text = json.dumps(valid_dict(name="Essai é"), ensure_ascii=False)
    refused(write_project(tmp_path, text.encode("latin-1")), "not UTF-8")


def test_accept_utf8_bom(tmp_path):
    content = b"\xef\xbb\xbf" + json.dumps(valid_dict()).encode("utf-8")
    assert Project.open(write_project(tmp_path, content)).name == "Test"


def test_refuse_invalid_json(tmp_path):
    refused(write_project(tmp_path, "{not json"), "Invalid JSON")


def test_refuse_top_level_not_object(tmp_path):
    refused(write_project(tmp_path, "[1, 2]"), "top level")


@pytest.mark.parametrize("version", [..., "1", True, 1.0, None])
def test_refuse_version_not_integer(tmp_path, version):
    refused(write_project(tmp_path, valid_dict(format_version=version)), "must be an integer")


def test_refuse_newer_version(tmp_path):
    refused(write_project(tmp_path, valid_dict(format_version=2)), "newer version")


@pytest.mark.parametrize("version", [0, -1])
def test_refuse_version_below_one(tmp_path, version):
    refused(write_project(tmp_path, valid_dict(format_version=version)), "Invalid format_version")


@pytest.mark.parametrize("key", ["name", "created", "modified", "units", "mesh"])
def test_refuse_missing_key(tmp_path, key):
    refused(write_project(tmp_path, valid_dict(**{key: ...})), f"missing required.*{key}")


def test_refuse_unknown_top_key(tmp_path):
    refused(write_project(tmp_path, valid_dict(extra=1)), "unknown field.*extra")


def test_refuse_unknown_mesh_key(tmp_path):
    mesh = mesh_entry() | {"scale": 1e-3}
    refused(write_project(tmp_path, valid_dict(mesh=mesh)), "unknown field.*scale")


@pytest.mark.parametrize("key", ["path", "size", "sha256"])
def test_refuse_missing_mesh_key(tmp_path, key):
    mesh = mesh_entry()
    mesh.pop(key)
    refused(write_project(tmp_path, valid_dict(mesh=mesh)), f"mesh: missing.*{key}")


@pytest.mark.parametrize("changes, match", [
    ({"name": 42}, "name"),
    ({"name": "   "}, "name"),
    ({"created": "yesterday"}, "created"),
    ({"created": "2026-11-17T14:32:11"}, "created"),        # no UTC offset
    ({"created": "2026-11-17T14:32+01:00"}, "created"),     # no seconds
    ({"modified": "2026-13-40T14:32:11+01:00"}, "modified"),  # impossible date
    ({"units": "mm"}, "units"),
    ({"units": None}, "units"),
    ({"mesh": "meshes/plate.msh"}, "mesh must be an object"),
    ({"mesh": mesh_entry(path=3)}, "mesh.path"),
    ({"mesh": mesh_entry(size="big")}, "mesh.size"),
    ({"mesh": mesh_entry(size=True)}, "mesh.size"),
    ({"mesh": mesh_entry(size=-1)}, "mesh.size"),
    ({"mesh": mesh_entry(sha256="z")}, "mesh.sha256"),
    ({"mesh": mesh_entry(sha256="A" * 64)}, "mesh.sha256"),  # uppercase
])
def test_refuse_wrong_value(tmp_path, changes, match):
    refused(write_project(tmp_path, valid_dict(**changes)), match)


@pytest.mark.parametrize("path, match", [
    ("C:/plate.msh", "absolute"),
    ("/meshes/plate.msh", "absolute"),
    ("meshes\\plate.msh", "'\\\\'"),
    ("meshes/../plate.msh", r"'\.\.'"),
    ("../outside/plate.msh", r"'\.\.'"),
    ("meshes//plate.msh", "empty"),
    ("plate.msh", "under meshes/"),
    ("other/plate.msh", "under meshes/"),
    ("meshes/missing.msh", "does not exist"),
])
def test_refuse_bad_mesh_path(tmp_path, path, match):
    refused(write_project(tmp_path, valid_dict(mesh=mesh_entry(path=path))), match)


def test_refuse_unreadable_mesh(tmp_path):
    pytest.importorskip("gmsh")
    write_project(tmp_path, valid_dict(mesh=mesh_entry()))
    (tmp_path / "meshes" / "plate.msh").write_text("this is not a mesh")
    refused(tmp_path, "cannot be read")


# ---------------------------------------------------------------- open: mesh

def test_open_with_mesh(project_with_mesh):
    p = Project.open(project_with_mesh)
    assert p.warnings == []
    assert p.mesh_file == project_with_mesh.resolve() / "meshes" / "plate.msh"
    assert p.surface_mesh is not None and p.surface_mesh.n_triangles > 0
    assert isinstance(p.data.mesh, MeshInfo)


def test_warn_when_mesh_size_changed(project_with_mesh):
    with (project_with_mesh / "meshes" / "plate.msh").open("a") as f:
        f.write("\n")
    p = Project.open(project_with_mesh)
    assert len(p.warnings) == 1 and "bytes" in p.warnings[0]


def test_warn_when_mesh_content_changed_same_size(project_with_mesh):
    raw = json.loads((project_with_mesh / "project.json").read_text(encoding="utf-8"))
    raw["mesh"]["sha256"] = "0" * 64
    write_project(project_with_mesh, raw)
    p = Project.open(project_with_mesh)
    assert len(p.warnings) == 1 and "SHA-256" in p.warnings[0]


def test_open_never_writes(project_with_mesh):
    with (project_with_mesh / "meshes" / "plate.msh").open("a") as f:
        f.write("\n")  # triggers a warning, which must not "repair" the file
    project_file = project_with_mesh / "project.json"
    before = (project_file.read_bytes(), project_file.stat().st_mtime_ns)
    Project.open(project_with_mesh)
    assert (project_file.read_bytes(), project_file.stat().st_mtime_ns) == before
