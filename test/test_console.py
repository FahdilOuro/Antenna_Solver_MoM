"""
Console messages on a narrow-encoding stream (harmolab/utils/console.py).

On Windows, stdout redirected to a file or a pipe is encoded in cp1252, which has
no λ, Ω, ✓ ...: a plain print() of such a message raised UnicodeEncodeError and
stopped the simulation (mesh_and_gap_parameters, check_simulation_stability,
the power budget of efield2, ...).
"""
import ast
import io
import sys
from pathlib import Path

import pytest

from harmolab.utils.console import console_print
from harmolab.utils.mesh.gmsh_function import check_simulation_stability, mesh_and_gap_parameters

PACKAGE = Path(__file__).resolve().parents[1] / "harmolab"


def cp1252_stream():
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252", newline="")


def written(stream):
    stream.flush()
    return stream.buffer.getvalue().decode(stream.encoding)


def test_narrow_stream_gets_ascii_stand_ins():
    stream = cp1252_stream()
    console_print("λ = 1 m", "Z = 50 Ω", "✓ OK", "⚠️ x ≥ 3 → y", file=stream)
    assert written(stream) == "lambda = 1 m Z = 50 Ohm OK OK ! x >= 3 -> y\n"


def test_symbols_the_stream_can_encode_are_kept():
    stream = cp1252_stream()
    console_print("90° — 2×3 · λ", file=stream)          # °, —, ×, · are in cp1252
    assert written(stream) == "90° — 2×3 · lambda\n"


def test_unknown_character_becomes_question_mark():
    stream = cp1252_stream()
    console_print("ψ", file=stream)
    assert written(stream) == "?\n"


@pytest.mark.parametrize("args, kwargs", [
    (("λ = 1 m", "Ω", 3, 2.5), {}),
    (("a", "b"), {"sep": "|", "end": "!"}),
    (("a", "b"), {"sep": None, "end": None}),
    ((), {}),
])
def test_same_text_as_print_on_a_utf8_stream(args, kwargs):
    expected, got = io.StringIO(), io.StringIO()
    print(*args, file=expected, **kwargs)
    console_print(*args, file=got, **kwargs)
    assert got.getvalue() == expected.getvalue()


def test_default_stream_is_the_current_stdout(monkeypatch):
    stream = cp1252_stream()
    monkeypatch.setattr(sys, "stdout", stream)
    console_print("λ")
    assert written(stream) == "lambda\n"


def test_mesh_and_gap_parameters_on_a_cp1252_stdout(monkeypatch):
    stream = cp1252_stream()
    monkeypatch.setattr(sys, "stdout", stream)
    mesh_size, gap_width, wavelength = mesh_and_gap_parameters(300e6, resolution=60, gap_fraction=0.05)
    assert wavelength == pytest.approx(1.0)
    assert mesh_size == pytest.approx(1.0 / 60)
    assert gap_width == pytest.approx(0.05)
    assert written(stream).startswith("lambda = 1.0000 m")


def test_check_simulation_stability_on_a_cp1252_stdout(monkeypatch):
    stream = cp1252_stream()
    monkeypatch.setattr(sys, "stdout", stream)
    assert check_simulation_stability(72.74 + 4.09j, 300e6, 1.0 / 60, 0.05)
    out = written(stream)
    assert "Ohm" in out and "Overall: OK PASS" in out


def test_no_plain_print_of_text_cp1252_cannot_encode():
    """Every print() of the package whose text cp1252 cannot encode goes through console_print."""
    offenders = []
    for f in sorted(PACKAGE.rglob("*.py")):
        if {"antenna_simulation", "performance"} & set(f.parts):
            continue
        src = f.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                try:
                    ast.get_source_segment(src, node).encode("cp1252")
                except UnicodeEncodeError:
                    offenders.append(f"{f.relative_to(PACKAGE.parent).as_posix()}:{node.lineno}")
    assert not offenders, f"use console_print for: {offenders}"
