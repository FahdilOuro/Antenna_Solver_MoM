# HarmoLab brand kit (v2)

The reference copy of the logo files. The website, the README and the interface use copies of
these files (they must stay identical, `test/interface/test_brand.py` checks it):

| File | Use | Copied to |
|------|-----|-----------|
| `harmolab-website-light.svg`, `-dark.svg` | Full logo (mark + wordmark + tagline), 1000 × 300 | `documentation/source/_static/brand/` (landing page), README (via GitHub raw URLs) |
| `harmolab-app-light.svg`, `-dark.svg` | Application icon, 256 × 256 | `documentation/source/_logos/` (header, favicon), `interface/gui/resources/logo/` (window icon) |
| `harmolab-app-monochrome-light.svg`, `-dark.svg` | One-colour icon, for small or single-colour uses | `interface/gui/resources/logo/` |
| `harmolab-loading-light.svg`, `-dark.svg` | Loading screen (SVG animation), 360 × 360 | `interface/gui/resources/logo/` (start-up screen) |

The mark is a coiled snake, the body a gradient from deep navy to cyan, crossed by an orange
arrow. The files are editable vectors; the text of the website and loading files uses the fonts
Inter, Montserrat or Arial, whichever the viewer has.

## Colours

| Name | Value | Where it comes from | Use |
|------|-------|---------------------|-----|
| Navy | `#0B2D5B` | wordmark "Harmo" (light) | text on light backgrounds |
| Night | `#061A35` | background of the dark files | dark backgrounds |
| Deep | `#062653` | start of the snake gradient | |
| Blue | `#087FB5` | middle of the snake gradient | graphics; 4.46:1 on white, too low for text |
| Blue, text | `#0771A2` | Blue, slightly darkened | links, selection, text on white (5.39:1) |
| Cyan | `#12C5E7` | end of the snake gradient | graphics |
| Lab cyan | `#16B9DD` | wordmark "Lab" | accents, links on dark backgrounds (7.47:1 on Night) |
| Amber | `#F6A623` | start of the arrow gradient | arrows, highlights on dark backgrounds |
| Orange | `#F07818` | end of the arrow gradient | the excitation: ports, feed arrows (graphics only on white) |
| Orange, text | `#B35300` | Orange, darkened | orange text on white (5.06:1) |
| Muted | `#59738D` / `#B7C9DD` | tagline, light / dark | secondary text |
| Paper | `#F5F9FF` | wordmark "Harmo" (dark) | text on dark backgrounds, very light backgrounds |

Meaning, as in the logo: blue to cyan is the structure and its current; orange is what drives it
(a port, an incident wave). Keep orange for excitations in figures and in the interface.
