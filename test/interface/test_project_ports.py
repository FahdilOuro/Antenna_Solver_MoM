"""Ports, study and the format 1 -> 2 migration of interface/core/project.py
(interface/README.md: "Ports", "Study", "Versioning")."""

import json
import math

import pytest

from interface.core import project as project_module
from interface.core.project import FORMAT_VERSION, PortDef, Project, ProjectError, StudyDef

FEED = PortDef("feed", point=(0.0, 0.0, 0.0), direction=(0.0, 1.0, 0.0))


def port_entry(**changes):
    """A valid port of project.json; `key=...` removes a key."""
    entry = {"name": "feed", "type": "delta_gap_edge", "point": [0.0, 0.0, 0.0],
             "direction": [0.0, 1.0, 0.0], "amplitude": 1.0, "phase_deg": 0.0}
    for key, value in changes.items():
        if value is ...:
            entry.pop(key)
        else:
            entry[key] = value
    return entry


def study_entry(**changes):
    entry = {"type": "radiation", "frequency": 75e6, "reference_impedance": 50.0}
    for key, value in changes.items():
        if value is ...:
            entry.pop(key)
        else:
            entry[key] = value
    return entry


def project_dict(version=FORMAT_VERSION, **changes):
    data = {
        "format_version": version,
        "name": "Test",
        "created": "2026-11-17T14:32:11+01:00",
        "modified": "2026-11-17T15:07:42+01:00",
        "units": "SI",
        "mesh": None,
    }
    if version >= 2:
        data |= {"ports": [], "study": None}
    data |= changes
    return data


def write(directory, content, text=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meshes").mkdir(exist_ok=True)
    (directory / "project.json").write_text(text if text is not None else json.dumps(content),
                                            encoding="utf-8")
    return directory


# ---------------------------------------------------------------- migration

def test_format_1_opens_as_current_format_without_writing(tmp_path):
    write(tmp_path, project_dict(version=1))
    before = (tmp_path / "project.json").read_bytes()
    p = Project.open(tmp_path)
    assert p.migrated_from == 1
    assert p.data.format_version == FORMAT_VERSION
    assert p.ports == [] and p.study is None
    assert (tmp_path / "project.json").read_bytes() == before  # opening never writes


def test_format_1_is_written_in_current_format_at_the_next_change(tmp_path):
    write(tmp_path, project_dict(version=1))
    p = Project.open(tmp_path)
    p.set_study(StudyDef(1e9))
    raw = json.loads((tmp_path / "project.json").read_text(encoding="utf-8"))
    assert raw["format_version"] == FORMAT_VERSION
    assert list(raw)[-2:] == ["ports", "study"]
    assert Project.open(tmp_path).migrated_from is None


@pytest.mark.parametrize("key", ["ports", "study"])
def test_format_1_with_a_key_of_format_2_is_refused(tmp_path, key):
    write(tmp_path, project_dict(version=1, **{key: None}))
    with pytest.raises(ProjectError, match=f"unknown field.*{key}.*format version 1"):
        Project.open(tmp_path)


def test_current_format_has_no_migration(tmp_path):
    write(tmp_path, project_dict())
    assert Project.open(tmp_path).migrated_from is None


# ---------------------------------------------------------------- reading

def test_ports_and_study_are_read(tmp_path):
    second = port_entry(name="P2", point=[0, 0.5, 0], direction=[0, -2, 0],
                        amplitude=2, phase_deg=-90)
    write(tmp_path, project_dict(ports=[port_entry(), second], study=study_entry()))
    p = Project.open(tmp_path)
    assert p.ports == [FEED, PortDef("P2", (0.0, 0.5, 0.0), (0.0, -2.0, 0.0), 2.0, -90.0)]
    assert all(isinstance(x, float) for x in p.port("P2").point)  # JSON 0 -> 0.0
    assert p.study == StudyDef(75e6, 50.0)


@pytest.mark.parametrize("ports, match", [
    ("feed", "ports must be a list"),
    (["feed"], r"ports\[0\] must be an object"),
    ([port_entry(name=...)], r"ports\[0\]: missing.*name"),
    ([port_entry(gap=1)], r"ports\[0\]: unknown field.*gap"),
    ([port_entry(name="")], "name"),
    ([port_entry(name=" feed")], "surrounding spaces"),
    ([port_entry(name=3)], "name"),
    ([port_entry(), port_entry()], "Two ports are named 'feed'"),
    ([port_entry(type="enhanced_gap")], "type must be 'delta_gap_edge'"),
    ([port_entry(point=[0, 0])], r"point must be a list of 3"),
    ([port_entry(point=[0, True, 0])], r"point must be a list of 3"),
    ([port_entry(point=[0, "0", 0])], r"point must be a list of 3"),
    ([port_entry(direction=[0, 0, 0])], "zero vector"),
    ([port_entry(amplitude=0)], "amplitude must be a finite number > 0"),
    ([port_entry(amplitude=-1)], "amplitude"),
    ([port_entry(phase_deg="0")], "phase_deg"),
])
def test_bad_ports_are_refused(tmp_path, ports, match):
    write(tmp_path, project_dict(ports=ports))
    with pytest.raises(ProjectError, match=match):
        Project.open(tmp_path)


@pytest.mark.parametrize("study, match", [
    ("75 MHz", "study must be an object or null"),
    (study_entry(frequency=...), "study: missing.*frequency"),
    (study_entry(mode=1), "study: unknown field.*mode"),
    (study_entry(type="scattering"), "study.type must be 'radiation'"),
    (study_entry(frequency=0), "study.frequency"),
    (study_entry(frequency=-1e6), "study.frequency"),
    (study_entry(reference_impedance=0), "study.reference_impedance"),
])
def test_bad_study_is_refused(tmp_path, study, match):
    write(tmp_path, project_dict(study=study))
    with pytest.raises(ProjectError, match=match):
        Project.open(tmp_path)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_refused(tmp_path, value):
    """json.loads accepts NaN and Infinity, which are not JSON."""
    text = json.dumps(project_dict(study=study_entry())).replace("75000000.0", value)
    write(tmp_path, None, text=text)
    with pytest.raises(ProjectError, match="study.frequency"):
        Project.open(tmp_path)


# ---------------------------------------------------------------- editing

def test_port_edits_are_saved_and_read_back(tmp_path):
    p = Project.create(tmp_path / "p", "P")
    p.add_port(FEED)
    p.add_port(PortDef("P2", (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)))
    p.replace_port("feed", PortDef("centre", (0.0, 0.0, 0.0), (0.0, -1.0, 0.0), 2.0, 45.0))
    again = Project.open(tmp_path / "p")
    assert [port.name for port in again.ports] == ["centre", "P2"]  # same position
    assert again.port("centre").amplitude == 2.0
    p.remove_port("P2")
    assert [port.name for port in Project.open(tmp_path / "p").ports] == ["centre"]


def test_study_is_saved_and_removed(tmp_path):
    p = Project.create(tmp_path / "p", "P")
    p.set_study(StudyDef(2.4e9, 75.0))
    assert Project.open(tmp_path / "p").study == StudyDef(2.4e9, 75.0)
    p.set_study(None)
    assert Project.open(tmp_path / "p").study is None


@pytest.mark.parametrize("edit, match", [
    (lambda p: p.add_port(FEED), "Two ports are named 'feed'"),
    (lambda p: p.add_port(PortDef("x", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))), "zero vector"),
    (lambda p: p.add_port(PortDef("x", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), amplitude=0.0)),
     "amplitude"),
    (lambda p: p.add_port(PortDef("x", (0.0, math.nan, 0.0), (1.0, 0.0, 0.0))), "point"),
    (lambda p: p.replace_port("nothing", FEED), "No port named 'nothing'"),
    (lambda p: p.replace_port("feed", PortDef("P2", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))),
     "Two ports are named 'P2'"),
    (lambda p: p.remove_port("nothing"), "No port named 'nothing'"),
    (lambda p: p.set_study(StudyDef(0.0)), "study.frequency"),
])
def test_refused_edit_changes_nothing(tmp_path, edit, match):
    p = Project.create(tmp_path / "p", "P")
    p.add_port(FEED)
    p.add_port(PortDef("P2", (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)))
    before, ports_before = p.project_file.read_bytes(), p.ports
    with pytest.raises(ProjectError, match=match):
        edit(p)
    assert p.ports == ports_before
    assert p.project_file.read_bytes() == before
    assert Project.open(tmp_path / "p").ports == p.ports


def test_failed_save_restores_memory(tmp_path, monkeypatch):
    p = Project.create(tmp_path / "p", "P")
    before = p.project_file.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(project_module.os, "replace", fail)
    with pytest.raises(ProjectError, match="disk full"):
        p.add_port(FEED)
    assert p.ports == [] and p.project_file.read_bytes() == before


def test_ports_property_is_a_copy(tmp_path):
    p = Project.create(tmp_path / "p", "P")
    p.ports.append(FEED)
    assert p.ports == []


@pytest.mark.parametrize("amplitude, phase, expected", [
    (1.0, 0.0, 1 + 0j),
    (2.0, 90.0, 2j),
    (1.0, 180.0, -1 + 0j),
])
def test_port_voltage(amplitude, phase, expected):
    port = PortDef("p", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), amplitude, phase)
    assert port.voltage == pytest.approx(expected, abs=1e-15)
