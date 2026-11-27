"""
Bring the French translation of the site up to date with the English pages.

Run from the repository root, with the documentation environment:

    documentation/.venv/Scripts/python documentation/update_translations.py           # update, then report
    documentation/.venv/Scripts/python documentation/update_translations.py --status  # report only

1. Sphinx's gettext builder extracts the text of every page (one message per
   paragraph, heading, list item, caption...) into documentation/_build/gettext/.
2. Each page's messages are merged into
   documentation/locale/fr/LC_MESSAGES/<page>.po:
   - a new paragraph is added with an empty translation;
   - a paragraph whose English text changed is marked "fuzzy", with the old
     translation kept as a starting point. The French site shows it in
     English until the translation is checked and the "#, fuzzy" line removed;
   - a paragraph that no longer exists is dropped.
3. The number of translated, fuzzy and untranslated messages is printed per page.

Translate by filling the msgstr "" entries of the .po files (any text editor or
a .po editor such as Poedit). Keep roles, references and math exactly as in the
English text ({doc}`...`, {eq}`...`, {footcite:p}`...`, $...$): the build checks
that a translation keeps the same references.

The API pages are generated from the solver's docstrings, which stay in English:
only their titles and introductions are translated.

Uses babel, which Sphinx already installs; nothing else is needed.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from babel.messages.pofile import read_po, write_po

DOC = Path(__file__).resolve().parent
SOURCE = DOC / "source"
POT_DIR = DOC / "_build" / "gettext"
PO_DIR = DOC / "locale" / "fr" / "LC_MESSAGES"


def extract():
    """Run the gettext builder: one .pot template per page."""
    subprocess.run([sys.executable, "-m", "sphinx", "-q", "-b", "gettext",
                    str(SOURCE), str(POT_DIR)], check=True)


def merge(pot_path):
    """Merge one template into its .po file; return the .po path."""
    rel = pot_path.relative_to(POT_DIR).with_suffix(".po")
    po_path = PO_DIR / rel
    with open(pot_path, "rb") as f:
        template = read_po(f)
    if po_path.exists():
        with open(po_path, "rb") as f:
            catalog = read_po(f, locale="fr")
        catalog.update(template, update_header_comment=False)
    else:
        with open(pot_path, "rb") as f:
            catalog = read_po(f, locale="fr")
    po_path.parent.mkdir(parents=True, exist_ok=True)
    with open(po_path, "wb") as f:
        write_po(f, catalog, width=0, ignore_obsolete=True, omit_header=False,
                 include_previous=False, sort_output=False)
    return po_path


def status(po_path):
    """(translated, fuzzy, untranslated) messages of one .po file."""
    with open(po_path, "rb") as f:
        catalog = read_po(f)
    done = fuzzy = todo = 0
    for message in catalog:
        if not message.id:
            continue
        if message.fuzzy:
            fuzzy += 1
        elif message.string:
            done += 1
        else:
            todo += 1
    return done, fuzzy, todo


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--status", action="store_true",
                        help="only report; do not extract or merge")
    args = parser.parse_args()

    if not args.status:
        extract()
        for pot_path in sorted(POT_DIR.rglob("*.pot")):
            merge(pot_path)

    totals = [0, 0, 0]
    print(f"{'page':48s} {'translated':>10s} {'fuzzy':>6s} {'to do':>6s}")
    for po_path in sorted(PO_DIR.rglob("*.po")):
        counts = status(po_path)
        totals = [t + c for t, c in zip(totals, counts)]
        page = po_path.relative_to(PO_DIR).with_suffix("").as_posix()
        print(f"{page:48s} {counts[0]:10d} {counts[1]:6d} {counts[2]:6d}")
    print(f"{'total':48s} {totals[0]:10d} {totals[1]:6d} {totals[2]:6d}")


if __name__ == "__main__":
    main()
