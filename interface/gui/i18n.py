"""Languages of the interface: English (the default) and French.

Every text the window shows goes through `tr`: tr("Add port…") gives the
text in the current language. A text with values is a template with named
fields, filled after translation:

    tr("Run {run} completed").format(run=run.id)

The French texts are in translations_fr.py; test/interface/test_i18n.py checks
that every tr("...") of the interface has one, with the same fields.

The language is a preference of the application (QSettings key "language"),
like the theme: it is not part of the project. What the solver prints, and the
error messages of interface.core and of the solver, stay in English.
"""

from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator

from interface.gui.translations_fr import FRENCH

# Language code -> its own name (shown in View > Language in every language).
LANGUAGES = {"en": "English", "fr": "Français"}
DEFAULT_LANGUAGE = "en"
SETTINGS_KEY = "language"

_CATALOGUES = {"en": {}, "fr": FRENCH}
_language = DEFAULT_LANGUAGE
_qt_translators: list[QTranslator] = []


def language() -> str:
    """The code of the current language ("en" or "fr")."""
    return _language


def tr(text: str) -> str:
    """`text` (English) in the current language; itself if it has no translation."""
    return _CATALOGUES[_language].get(text, text)


def set_language(code: str, app=None) -> None:
    """Make `code` the current language.

    With `app` (the QApplication), Qt's own texts change too: the buttons of
    the standard dialogs (Yes, No, Cancel), the file dialogs, the context
    menus of text fields. Texts already shown are not changed here: the main
    window rewrites its own (MainWindow.set_language).
    """
    global _language
    if code not in LANGUAGES:
        raise ValueError(f"Unknown language {code!r}; known: {', '.join(LANGUAGES)}")
    _language = code
    if app is not None:
        _install_qt_translations(app, code)


def _install_qt_translations(app, code: str) -> None:
    for translator in _qt_translators:
        app.removeTranslator(translator)
    _qt_translators.clear()
    if code == DEFAULT_LANGUAGE:
        return
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    translator = QTranslator(app)
    if translator.load(QLocale(code), "qtbase", "_", folder):
        app.installTranslator(translator)
        _qt_translators.append(translator)
