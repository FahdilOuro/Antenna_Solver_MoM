# Bundled fonts

The interface ships its own fonts, so it looks the same on every machine, whether or
not the fonts are installed there. They are loaded at start-up by
[`interface/gui/fonts.py`](../../fonts.py) (`QFontDatabase.addApplicationFont`);
nothing is installed in the system.

| File | Family | Used for |
|------|--------|----------|
| `IosevkaAile-Regular.ttf`, `IosevkaAile-Bold.ttf` | Iosevka Aile (quasi-proportional) | the whole interface (default font) |
| `Iosevka-Regular.ttf`, `Iosevka-Bold.ttf` | Iosevka (fixed width) | the console |

## Origin and licence

[Iosevka](https://github.com/be5invis/Iosevka) **v34.9.1** by Renzhi Li (Belleve Invis),
packages `PkgTTF-IosevkaAile-34.9.1.zip` and `PkgTTF-Iosevka-34.9.1.zip` of the GitHub
release. Licence: SIL Open Font License 1.1, see [`OFL.md`](OFL.md), which must stay
next to the fonts. The licence declares no Reserved Font Name, so the reduced files
below keep the original names.

## Reduced character set

The original files are about 11 MB each (thousands of glyphs). They were reduced with
`fontTools.subset` (fontTools 4.58) to about 220 KB, keeping: Latin with accents
(U+0020–017F), Greek (U+0370–03FF), punctuation (— … ‘ ’ “ ” •), super/subscripts,
€, letter-like symbols (Ω), arrows, mathematical operators (≈ ≤ ≥ ∞ ∂ ∇ √ ∑),
technical symbols, box drawing, geometric shapes. A character outside this set is
drawn with a system fallback font.

To add characters, rerun on the original files (do not subset a subset):

```
python -m fontTools.subset IosevkaAile-Regular.ttf ^
  --unicodes=U+0020-007E,U+00A0-017F,U+0370-03FF,U+2000-206F,U+2070-209F,U+20AC,U+2100-214F,U+2190-21FF,U+2200-22FF,U+2300-23FF,U+2500-257F,U+25A0-25FF,U+FFFD ^
  --name-IDs=* --name-legacy --name-languages=* ^
  --output-file=IosevkaAile-Regular.ttf
```

(same for the three other files; `^` continues the line in `cmd`, use `` ` `` in PowerShell).
