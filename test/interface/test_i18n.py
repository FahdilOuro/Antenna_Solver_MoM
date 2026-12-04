"""Languages of the interface (interface/gui/i18n.py, translations_fr.py).

The French catalogue must hold every text the interface shows, with the same
template fields and keyboard mnemonics, and nothing else; the window must
switch language at once, and back.
"""

import ast
import os
import string
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtWidgets import QApplication  # noqa: E402

from interface.gui import i18n  # noqa: E402
from interface.gui.translations_fr import FRENCH  # noqa: E402

GUI = Path(__file__).resolve().parents[2] / "interface" / "gui"


def literal_texts() -> set[str]:
    """Every text given as a literal to tr(), and to the window's _action,
    _menu and _add_dock helpers (which call tr themselves)."""
    texts = set()
    for path in GUI.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            if getattr(node.func, "id", None) == "tr":
                index = 0
            elif getattr(node.func, "attr", None) in ("_action", "_add_dock"):
                index = 0
            elif getattr(node.func, "attr", None) == "_menu":
                index = 1
            else:
                continue
            if len(node.args) > index and isinstance(node.args[index], ast.Constant):
                texts.add(node.args[index].value)
    return texts


def dynamic_texts() -> set[str]:
    """Texts given to tr() through a variable: labels of tables."""
    from interface.gui.dialogs import CUSTOM_DIRECTION, EXPORT_BACKGROUNDS, EXPORT_FORMATS
    from interface.gui.main_window import _LOG_PREFIX, _TREE_ROOTS
    from interface.gui.mesh_view import STANDARD_VIEWS
    from interface.gui.results import english_texts
    from interface.gui.theme import THEMES

    return ({label for label, *_ in STANDARD_VIEWS.values()} | english_texts()
            | set(EXPORT_FORMATS.values()) | set(EXPORT_BACKGROUNDS.values())
            | {CUSTOM_DIRECTION} | set(THEMES) | set(_TREE_ROOTS.values())
            | {prefix for prefix in _LOG_PREFIX.values() if prefix}
            | {"Project", "Properties", "Console"})


def fields(text: str) -> list[str]:
    return sorted(name for _, name, _, _ in string.Formatter().parse(text) if name is not None)


@pytest.fixture
def app():
    app = QApplication.instance() or QApplication([])
    yield app
    i18n.set_language("en", app)


def test_every_text_has_a_french_translation():
    missing = sorted((literal_texts() | dynamic_texts()) - set(FRENCH))
    assert not missing, f"no French text for: {missing}"


def test_no_unused_translation():
    unused = sorted(set(FRENCH) - literal_texts() - dynamic_texts())
    assert not unused, f"translated but never shown: {unused}"


@pytest.mark.parametrize("english", sorted(FRENCH))
def test_translation_keeps_fields_and_mnemonic(english):
    french = FRENCH[english]
    assert french.strip(), english
    assert fields(french) == fields(english), english
    assert french.count("&") == english.count("&"), english


def test_tr_follows_the_language(app):
    assert i18n.language() == "en"
    assert i18n.tr("&File") == "&File"
    i18n.set_language("fr", app)
    assert i18n.tr("&File") == "&Fichier"
    assert i18n.tr("not in the catalogue") == "not in the catalogue"
    with pytest.raises(ValueError, match="Unknown language"):
        i18n.set_language("de")


def test_window_switches_language_and_back(app, tmp_path):
    from PySide6.QtCore import QSettings

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    from interface.gui.main_window import MainWindow

    window = MainWindow()
    try:
        titles = lambda: [a.text() for a in window.menuBar().actions()]  # noqa: E731
        assert titles() == ["&File", "&Simulation", "&View"]
        window.set_language("fr")
        assert titles() == ["&Fichier", "&Simulation", "&Affichage"]
        assert window.act_add_port.text() == "&Ajouter un port…"
        assert window.dock_properties.windowTitle() == "Propriétés"
        assert window.tree_items["Studies"].text(0) == "Études"
        assert window.view_actions["front"].toolTip() == "Vue : Face (1)"
        assert QSettings().value(i18n.SETTINGS_KEY) == "fr"
        assert window.console.toPlainText().splitlines()[-1].endswith("Langue : Français.")
        window.set_language("en")
        assert titles() == ["&File", "&Simulation", "&View"]
        assert window.dock_properties.windowTitle() == "Properties"
    finally:
        window.close()
