"""Brand kit v2 (brand/README.md): the copies used by the site and the
interface are the reference files, and the interface renders them."""

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtWidgets import QApplication  # noqa: E402

from interface.gui import brand  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / "brand"

COPIES = {
    "harmolab-website-light.svg": ["documentation/source/_static/brand"],
    "harmolab-website-dark.svg": ["documentation/source/_static/brand"],
    "harmolab-app-light.svg": ["documentation/source/_logos", "interface/gui/resources/logo"],
    "harmolab-app-dark.svg": ["documentation/source/_logos", "interface/gui/resources/logo"],
    "harmolab-app-monochrome-light.svg": ["interface/gui/resources/logo"],
    "harmolab-app-monochrome-dark.svg": ["interface/gui/resources/logo"],
    "harmolab-loading-light.svg": ["interface/gui/resources/logo"],
    "harmolab-loading-dark.svg": ["interface/gui/resources/logo"],
}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_the_kit_is_complete():
    assert sorted(p.name for p in KIT.glob("*.svg")) == sorted(COPIES)


@pytest.mark.parametrize("name, folders", COPIES.items())
def test_copies_are_the_reference_files(name, folders):
    reference = (KIT / name).read_bytes()
    for folder in folders:
        assert (REPO / folder / name).read_bytes() == reference, f"{folder}/{name} differs from brand/"


@pytest.mark.parametrize("theme", ["Light", "Dark"])
def test_splash_screen_renders(app, theme):
    from interface.gui.__main__ import SPLASH_SIZE, splash_pixmap

    pixmap = splash_pixmap(theme, device_pixel_ratio=2.0)
    assert not pixmap.isNull()
    assert pixmap.width() == 2 * SPLASH_SIZE
    image = pixmap.toImage()
    # Near the top edge, inside the rounded corners: the background of the file.
    top = image.pixelColor(SPLASH_SIZE, 12).name().upper()
    assert top == ("#FFFFFF" if theme == "Light" else brand.NIGHT)
