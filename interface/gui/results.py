"""Results of a run, shown from the Results branch of the project tree.

As in the navigation tree of CST, every result of a run is an item of the
tree: selecting it shows it in the 3-D view, its values in the Properties
panel, and its display settings (colour map, scale, range...) in the Result
tool bar above the view, which appears only while a result is selected.

Each kind of result is a ResultView: a label for the tree, display settings
described as data (Choice, Toggle, Number: the window builds the tool bar from
them), the rows of the Properties panel, and a function that draws it. A new
result (far-field pattern, polar cuts, ...) is one more ResultView in
RESULT_VIEWS; the window needs no other change.

Labels are English and shown through interface.gui.i18n.tr (the French texts
are in translations_fr.py). The settings are an application preference, one
set per kind of result, remembered by the window (QSettings).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from interface.core.simulation import CURRENT_FILENAME
from interface.core.units import format_number
from interface.gui.i18n import tr
from interface.gui.mesh_view import COLORMAPS, DEFAULT_COLORMAP, colormap, to_polydata


# ------------------------------------------------------------------ settings

@dataclass(frozen=True)
class Choice:
    """One value among `options` (value -> English label): a combo box."""
    key: str
    label: str
    options: dict
    default: str
    enabled: Callable[[dict], bool] | None = None   # from the other values; None: always

    def check(self, value):
        return value if value in self.options else self.default


@dataclass(frozen=True)
class Toggle:
    """On or off: a check box."""
    key: str
    label: str
    default: bool
    enabled: Callable[[dict], bool] | None = None

    def check(self, value):
        return value if isinstance(value, bool) else self.default


@dataclass(frozen=True)
class Number:
    """A number in [minimum, maximum]: a spin box."""
    key: str
    label: str
    default: float
    minimum: float
    maximum: float
    decimals: int = 2
    suffix: str = ""
    enabled: Callable[[dict], bool] | None = None

    def check(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return self.default
        return float(min(max(value, self.minimum), self.maximum))


@dataclass
class DrawContext:
    """What a result view needs to draw itself, besides its settings."""
    mesh: object                 # interface.core.SurfaceMesh
    run: object                  # interface.core.simulation.Run
    colours: dict                # interface.gui.theme.view3d_colours
    show_edges: bool = True
    colour_bar: bool = True      # an exported image may leave it out
    factor: float = 1.0          # line widths and text sizes (exported images)


# ------------------------------------------------------------------ result views

@dataclass(frozen=True)
class ResultView:
    """A kind of result: subclasses give label, settings, rows and draw."""
    key: str
    label: str
    settings: tuple = field(default_factory=tuple)

    def available(self, run) -> bool:
        """True if `run` holds this result."""
        raise NotImplementedError

    def values(self, stored: dict | None = None) -> dict:
        """The settings: `stored` ones that are valid, defaults for the others."""
        stored = stored or {}
        return {s.key: s.check(stored.get(s.key, s.default)) for s in self.settings}

    def rows(self, ctx: DrawContext, point: Callable) -> list[tuple[str, str]]:
        """Rows of the Properties panel; `point` formats a point in metres."""
        return []

    def draw(self, plotter, ctx: DrawContext, values: dict) -> None:
        raise NotImplementedError

    def has_colour_bar(self, values: dict) -> bool:
        return False


# Scales of a magnitude: linear, or dB relative to the maximum (0 dB).
SCALES = {"linear": "Linear", "db": "dB"}
RANGES = {"auto": "Automatic", "fixed": "Fixed"}


def _is_db(values):
    return values["scale"] == "db"


def _fixed_linear(values):
    return values["scale"] == "linear" and values["range"] == "fixed"


@dataclass(frozen=True)
class SurfaceCurrentView(ResultView):
    """|J| per triangle, from surface_current.npy of the run (A/m, peak)."""
    key: str = "surface_current"
    label: str = "Surface current |J|"
    settings: tuple = (
        Choice("colormap", "Colour map", COLORMAPS, DEFAULT_COLORMAP),
        Choice("scale", "Scale", SCALES, "linear"),
        Number("dynamic_range", "Dynamic range", 40.0, 5.0, 200.0, 0, "dB", enabled=_is_db),
        Choice("range", "Range", RANGES, "auto", enabled=lambda v: not _is_db(v)),
        Number("minimum", "Min", 0.0, 0.0, 1e9, 3, "A/m", enabled=_fixed_linear),
        Number("maximum", "Max", 1.0, 0.0, 1e9, 3, "A/m", enabled=_fixed_linear),
        Toggle("smooth", "Smooth", False),
        Toggle("colour_bar", "Colour bar", True),
    )

    def available(self, run) -> bool:
        return run is not None and (run.path / CURRENT_FILENAME).is_file()

    @staticmethod
    def scalars(density: np.ndarray, values: dict) -> tuple[np.ndarray, str, tuple]:
        """What is coloured: (values per triangle, title of the colour bar,
        colour range). In dB: 20 log10(|J| / max), a field amplitude, clipped
        at minus the dynamic range."""
        density = np.asarray(density, dtype=float)
        if values["scale"] == "db":
            floor = -values["dynamic_range"]
            peak = float(np.max(density)) if density.size else 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                db = 20 * np.log10(density / peak) if peak > 0 else np.full_like(density, floor)
            return np.clip(np.nan_to_num(db, nan=floor, neginf=floor), floor, 0.0), "J (dB)", \
                (floor, 0.0)
        if values["range"] == "fixed":
            low, high = values["minimum"], values["maximum"]
            if high <= low:
                high = low + 1e-12
            return density, "J (A/m)", (low, high)
        low, high = float(np.min(density)), float(np.max(density))
        return density, "J (A/m)", (low, high if high > low else low + 1e-12)

    def rows(self, ctx, point):
        density = ctx.run.surface_current()
        centres = ctx.mesh.points[ctx.mesh.triangles].mean(axis=1)
        peak = int(np.argmax(density))
        return [
            (tr("Quantity"), tr("Surface current density |J| (peak), per triangle")),
            (tr("Maximum"), f"{format_number(float(density[peak]), 4)} A/m"),
            (tr("Minimum"), f"{format_number(float(np.min(density)), 4)} A/m"),
            (tr("Mean"), f"{format_number(float(np.mean(density)), 4)} A/m"),
            (tr("Location of the maximum"), point(centres[peak])),
        ]

    def draw(self, plotter, ctx, values):
        data, title, clim = self.scalars(ctx.run.surface_current(), values)
        polydata = to_polydata(ctx.mesh)
        polydata.cell_data[title] = data
        if values["smooth"]:
            polydata = polydata.cell_data_to_point_data()
        colour_bar = ctx.colour_bar and values["colour_bar"]
        plotter.add_mesh(
            polydata, scalars=title, cmap=colormap(values["colormap"]), clim=clim,
            show_edges=ctx.show_edges, edge_color=ctx.colours["edges"],
            line_width=0.5 * ctx.factor, show_scalar_bar=colour_bar,
            scalar_bar_args={"title": title, "color": ctx.colours["text"],
                             "fmt": "%.3g" if values["scale"] == "linear" else "%.0f",
                             "vertical": True,
                             "title_font_size": round(16 * ctx.factor),
                             "label_font_size": round(14 * ctx.factor),
                             "position_x": 0.86, "position_y": 0.1, "height": 0.7})

    def has_colour_bar(self, values):
        return values["colour_bar"]


# Every kind of result, in the order of the tree.
RESULT_VIEWS = {view.key: view for view in (SurfaceCurrentView(),)}


def available_views(run) -> list[ResultView]:
    """The result views `run` can show, in the order of RESULT_VIEWS."""
    return [view for view in RESULT_VIEWS.values() if view.available(run)]


def english_texts() -> set[str]:
    """Every label of the result views and their settings (for the catalogue test)."""
    texts = set()
    for view in RESULT_VIEWS.values():
        texts.add(view.label)
        for setting in view.settings:
            texts.add(setting.label)
            if isinstance(setting, Choice):
                texts.update(setting.options.values())
    return texts
