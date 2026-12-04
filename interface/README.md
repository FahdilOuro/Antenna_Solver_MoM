# interface/ — front end

This folder holds the **front end** (user interface) of HarmoLab, run with
`python -m interface.gui [project_folder]` from the repository root.

- Milestone 1: a main window (`gui/`) that imports a Gmsh `.msh` file (`core/`) and shows it in
  a 3-D view, with a light/dark theme.
- Milestone 2: projects (format below).
- Milestone 3: delta-gap ports, the study (radiation at one frequency), a run of the solver, and
  its result: Z_in, S11, input power, and the surface current |J| on the mesh; standard views,
  images for papers, English or French.
- Milestone 4: results in the project tree with a contextual tool bar (as CST), the far field:
  3-D pattern and polar cuts (directivity, gain, realized gain; components; main lobe).

The electromagnetic solver itself (MoM / RWG pipeline, characteristic modes, optimisation tools)
lives in [`../harmolab/`](../harmolab/); the front end calls the solver and does not reimplement any of
its physics. A port is placed by `harmolab.utils.ports.DeltaGapEdge` and a run is one call to
`harmolab.src.radiation_algorithm.radiation_algorithm`, the function the notebooks use: the
result is the one a notebook gives on the same mesh (checked by
`test/interface/test_simulation.py`).

Code layout:

```
interface/
├── core/            ← no Qt: usable from a notebook or a test
│   ├── mesh_model.py    read a .msh file (SurfaceMesh)
│   ├── project.py       project.json: create, open, import a mesh, ports, study, save
│   ├── simulation.py    port placement, runs (prepare, execute, read back)
│   ├── run_worker.py    the process in which the window runs the solver
│   └── units.py         display units (lengths, frequencies, complex values)
└── gui/             ← Qt (PySide6) and PyVista
    ├── main_window.py   tree, properties, console, 3-D view, menus, image export
    ├── dialogs.py       port, study and image-export dialogs
    ├── results.py       the results of a run (|J|, 3-D pattern, polar cuts): tree items, settings, drawing
    ├── mesh_view.py     meshes and port glyphs as PyVista objects; standard views; colour maps
    ├── i18n.py          languages: tr(), English (default) and French
    ├── translations_fr.py   the French texts
    ├── brand.py, theme.py, fonts.py   identity (brand kit v2, brand/), themes, fonts
    └── __main__.py      start-up: language, theme, start-up screen
```

# Using the interface (milestone 3)

1. *File > New project…*, then *File > Import mesh…* (a `.msh` file in metres).
2. *Simulation > Add port…*: a name, a point, the direction of the current at the port, and the
   source voltage. The dialog shows at once the mesh edge the solver will feed (highlighted in
   the 3-D view); OK stays disabled while no edge lies across the direction near the point.
   The geometry must provide such an edge: for a strip, a line across it at the feed.
3. *Simulation > Study settings…*: the frequency and Z0 (for S11). The dialog compares the
   longest mesh edge with λ (rule of thumb: shorter than λ/10).
4. *Simulation > Run* (F5). The solver runs in another process: its messages appear in the
   console, the window stays usable, and *Simulation > Stop* (Shift+F5) ends the run.
5. The results are under *Results* in the tree, as in CST's navigation tree: *Results > Run
   <id>* gives Z_in, S11, P_in and the port current in *Properties*; under it, each result of
   the run (today *Surface current |J|*) is shown in the 3-D view while it is selected, its values
   in *Properties*, and its display settings in the **Result** tool bar, which appears above the
   view only then. Selecting the mesh, a port or the study shows the model again. The run is
   marked **outdated** as soon as the mesh, a port or the study changes, and the next run
   replaces it.

**Results and their settings.** The tool bar of *Surface current |J|*: colour map (HarmoLab's
blue-to-cyan by default, which has no orange so that the ports stay visible; Viridis, Turbo,
Jet), linear scale (automatic or fixed range, in A/m) or dB (20 log10 |J|/max, with a dynamic
range), smooth shading (values averaged at the nodes, for figures), colour bar. The settings are
remembered per kind of result (application preference) and exported images use them. Each kind
of result is a `ResultView` of `gui/results.py`: its label, its settings described as data (the
tool bar is built from them), its *Properties* rows and its drawing; a new result is one more
class in `RESULT_VIEWS`.

**Far field.** Every run also computes the far field of its currents
(`harmolab/efield/far_field.py`: the equivalent dipoles of efield1-3, taken at r → ∞, on a θ-φ
grid of 2° and the three principal cuts at 0.5°), with the IEEE / CST angles (θ from +z, φ from +x
towards +y). Two results show it:

- *Far-field pattern (3D)*: a surface around the antenna whose distance from the centre and
  colour give the quantity — directivity (4πU/P_rad), gain (4πU/P_in, IEEE) or realized gain
  (4πU over the power available from Z0 sources, which also counts the mismatch); total, θ, φ,
  RHCP or LHCP component; dB with a dynamic range, or linear; size, opacity, the antenna or not.
- *Far-field cuts (polar)*: one principal cut (φ = 0°, φ = 90° or θ = 90°) on polar axes,
  in place of the 3-D view (as CST's 1-D plots); θ cuts read from −180° to 180° with 0° at the
  top, the θ = 90° cut by φ with 0° on the right; the θ and φ components can be added. The
  figure and *Properties* give the main lobe and its −3 dB width.

Their *Properties*: P_rad, P_in, P_rad/P_in (100 % for a PEC antenna, up to the discretisation),
the maximum directivity and its direction, the maximum gain and realized gain. *File > Export
image* writes the cuts with Matplotlib (PNG, or SVG/PDF/EPS fully vector).

Ports are drawn in the orange of the logo's arrow (the excitation), the feed edge and an arrow
along the current; the port being placed in the dialog is yellow.

**Views.** *View > Standard views* and the tool bar above the view, with FreeCAD's keys, on the
main keyboard or the keypad:

| Key | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|-----|---|---|---|---|---|---|---|
| View | isometric (default) | front | top | right | rear | bottom | left |

z is up; the front view looks along +y (the camera is on the −y side). F fits the scene to the
window, O switches the orthographic projection (no perspective).

**Images for a paper.** *File > Export image* (Ctrl+E) writes the view as it is framed: PNG at 1 to
6 times the size of the view (3 gives about 300 dpi at the width of a journal column), or SVG, PDF,
EPS (text, colour bar and lines as vectors, the surfaces as an embedded image); white background
(dark text, for a paper), the window's, or transparent (PNG); with or without the axes, the colour
bar and the port names. Replacing an existing file is asked first. The scene is drawn again off screen at the final size, so the image is the
view, finer. *File > Copy image* (Ctrl+Shift+C) copies the view as on screen, for slides.

**Language.** *View > Language*: English (default) or Français, applied at once and remembered
(application preference, not part of the project). The texts of the interface and of Qt's standard
dialogs are translated; what the solver prints and the error messages of the solver and of
`interface/core` stay in English. Input fields show numbers with the decimal separator of the
system (`0,5` on a French Windows).

# Project format — `project.json`

Every "project" is a **directory** on disk:

```
my_project/
├── project.json   ← metadata describing the project
├── meshes/        ← copies of the imported mesh files
└── runs/          ← one folder per simulation run (see "Runs")
```

`project.json` is the **single source of truth** describing what is in the project.
The application must be able to reconstruct the full editing state of the project from
this file plus the files it references, with no other hidden state.

This concerns the *project* only. Preferences of the application (theme, recent
projects, window layout) are stored with `QSettings`, outside the project, and are
not part of the format. Results are not editing state: they are in `runs/`, each run
described by its own `run.json`.

The directory may also contain a `.project.lock` or other runtime artifacts; the
format does **not** prescribe them.

---

## Schema — version 2

A project with a mesh, one port and the study:

```json
{
  "format_version": 2,
  "name": "Strip dipole",
  "created": "2026-12-01T14:32:11+01:00",
  "modified": "2026-12-01T15:07:42+01:00",
  "units": "SI",
  "mesh": {
    "path": "meshes/strip.msh",
    "size": 3127,
    "sha256": "42794fe01c7ef01df40ff96cf084a6a61b74223884de20778550dc37e5a78a68"
  },
  "ports": [
    {
      "name": "feed",
      "type": "delta_gap_edge",
      "point": [0.0, 0.0, 0.0],
      "direction": [0.0, 1.0, 0.0],
      "amplitude": 1.0,
      "phase_deg": 0.0
    }
  ],
  "study": {
    "type": "radiation",
    "frequency": 75000000.0,
    "reference_impedance": 50.0
  }
}
```

A project just created:

```json
{
  "format_version": 2,
  "name": "New project",
  "created": "2026-12-01T14:32:11+01:00",
  "modified": "2026-12-01T14:32:11+01:00",
  "units": "SI",
  "mesh": null,
  "ports": [],
  "study": null
}
```

### Fields

All keys are **required** (a key is never omitted; "no mesh" is `null`, not a missing key).
A *number* is a JSON integer or decimal number, finite (`NaN` and `Infinity` are refused), never
`true`/`false`.

| Field | Type | Rule |
|-------|------|------|
| `format_version` | integer | `2` for this schema (`1` is read and converted, see [Versioning](#versioning)). JSON `true`/`false` and `2.0` are not accepted. |
| `name` | string | Display name, not empty (after removing surrounding spaces). Free text, accents allowed. Independent of the directory name: renaming or moving the directory does not change it, and the two may differ. |
| `created` | string | Date and time of creation, ISO 8601 **with UTC offset**, to the second (`2026-11-17T14:32:11+01:00`). Written once, never changed. |
| `modified` | string | Same format. Set to the current time on **every save**. |
| `units` | string | Only `"SI"` (see [Units](#units)). |
| `mesh` | object or `null` | The mesh of the project, or `null` if none has been imported yet. |
| `mesh.path` | string | Path of the copied file, see [Mesh path](#mesh-path). |
| `mesh.size` | integer | Size of that file in bytes, ≥ 0. |
| `mesh.sha256` | string | SHA-256 of that file: 64 characters, lowercase hexadecimal. |
| `ports` | list | The ports, in order (see [Ports](#ports)); `[]` if none. |
| `study` | object or `null` | What to compute (see [Study](#study)), or `null` if not set up. |

### Ports

Each entry of `ports` is an object with exactly these keys:

| Field | Type | Rule |
|-------|------|------|
| `name` | string | Not empty, no space at the start or end, **unique** among the ports. |
| `type` | string | Only `"delta_gap_edge"` in version 2: a delta-gap source on one RWG edge (`harmolab.utils.ports.DeltaGapEdge`). |
| `point` | list of 3 numbers | Point near the feed, in metres. |
| `direction` | list of 3 numbers | Direction of positive current through the port, not the zero vector; its length does not matter. |
| `amplitude` | number | Source voltage, peak value in volts (the solver's convention: P = ½ Re(v i*)), > 0. |
| `phase_deg` | number | Phase of the source, in degrees. |

The edge is chosen by the solver, never stored: among the mesh edges lying across `direction`
(|e · u| < 10⁻³ for the unit vectors e of the edge and u of the direction), the one whose middle is
nearest to `point`. The port therefore follows the mesh: after a new mesh is imported, the same
port is placed on the new mesh, or reported as having no feed edge.

### Study

| Field | Type | Rule |
|-------|------|------|
| `type` | string | Only `"radiation"` in version 2: the transmitting problem at one frequency, every port driven by its source. |
| `frequency` | number | In hertz, > 0. |
| `reference_impedance` | number | Z0 in ohms, > 0, for the reflection coefficient S11 = (Z_in − Z0)/(Z_in + Z0). |

### Units

`"SI"` means every quantity of the project is in SI units, with no conversion. For the
mesh, the coordinates of the `.msh` file are read as **metres** (this is what
`interface/core/mesh_model.py` assumes). A geometry drawn in millimetres in Gmsh must
be scaled before import, otherwise the antenna is 1000 times too large. A scale or
unit field for the mesh would be a new format version. The window *shows* and *takes*
lengths in millimetres and frequencies in MHz; it converts them at that moment only.

### Mesh path

- Relative to the project directory, never absolute (no `/` at the start, no drive letter such as `C:`).
- Separator `/`, also on Windows, so the project opens on every system.
- Stays inside the project: no `..`, `.` or empty segment (`a//b`), no `\`.
- Points to an existing file under `meshes/`.

---

## Behaviour

### Creating a project

- The user picks a directory that is empty or does not exist yet. A directory that
  already contains a `project.json` is refused (that would overwrite another project).
- The application creates the directory, `meshes/`, `runs/`, and `project.json` with
  `"mesh": null`, `"ports": []`, `"study": null` and `created` = `modified` = now.

### Importing a mesh into a project

- The source file is read first (`load_msh`). If it is not a valid mesh, nothing is
  copied and the project is unchanged.
- The file is **copied** into `meshes/`, keeping its name. The project never refers to
  a file outside its directory, so it can be moved, zipped or sent as one folder.
- Name collision in `meshes/`: if the file there has the same SHA-256, it is reused;
  otherwise the copy gets a suffix (`plate_2.msh`, `plate_3.msh`, …). An existing
  file is never overwritten.
- A project has one mesh: importing another one replaces the `mesh` entry. The previous
  file stays in `meshes/` (nothing is deleted), it is simply no longer referenced. Ports
  and study are kept.
- `size` and `sha256` are computed from the copy, at import time only.

### Editing ports and the study

- Adding, changing or removing a port, and setting the study, save the project at once.
- The new content is checked with the same rules as when a file is opened (above) before
  it is written: a project the application saves can always be opened again. A refused
  change (a name already taken, a zero direction, …) leaves the project as it was, in
  memory and on disk. So does a failed save.

### Opening a project

Opening **never writes** `project.json`. The checks below are made in this order.

**Refused** (the project is not opened, the message says why):

1. `project.json` is missing, is not UTF-8, or is not valid JSON, or its top level is not an object.
2. `format_version` is missing or not an integer.
3. `format_version` > 2: "created by a newer version of the application". The file
   is not modified, so the newer version can still open it.
4. `format_version` < 1: invalid.
5. A required key is missing, or a key is **unknown** (at the top level, in `mesh`, in a
   port or in `study`). Since every new field means a new format version, an unknown key
   means the file is damaged. Ignoring it would also lose it silently at the next save.
   A version 1 file is checked against the keys of version 1 (so `ports` in a version 1
   file is refused), then converted.
6. A value has the wrong type or breaks its rule (tables above), including `units` other
   than `"SI"` and two ports with the same name.
7. `mesh.path` breaks the [path rules](#mesh-path) or the file does not exist.
8. The mesh file exists but is not a valid mesh (`load_msh` fails).

**Warning, then opened** (`Project.open()` returns the message in `project.warnings`;
the main window prints it in its console):

- The mesh file's size or SHA-256 differs from `mesh.size` / `mesh.sha256`: the file
  was changed outside the application. The size is compared first (fast); the SHA-256
  is computed only if the size matches. The stored values are **not** updated: to
  accept the new file, the user imports it again. The warning therefore comes back at
  each opening until then.

A port that finds no feed edge on the mesh does not prevent opening: the window marks it
in the tree, and a run is refused until the port is changed.

### Saving a project

- Encoding UTF-8, accents written as they are (`ensure_ascii=False`), 2-space
  indentation, keys in the order of the schema, newline at the end of the file.
- `modified` is set to the current time; the other fields are written as they are in memory.
- Atomic write: the content goes to a temporary file in the project directory
  (`project.json.<random>.tmp`, so two saves never collide), then replaces
  `project.json` in one operation. A crash during the save leaves the previous file intact.

---

## Runs

A run is one computation of the study. It is a folder `runs/<date>_<time>/` (for example
`runs/2026-12-01_14-39-47/`; `_2`, `_3`, … if two runs start in the same second):

```
runs/2026-12-01_14-39-47/
├── run.json             ← what was computed, from what, by which solver, and the results
├── solver.log           ← everything the solver printed (and the traceback of a failure)
├── surface_current.npy  ← |J| per triangle (A/m), in the order of the mesh triangles
├── far_field.npz        ← far field F_θ, F_φ (V) on a θ-φ grid (2°) and on the three principal
│                          cuts (0.5°): harmolab.efield.far_field.FarFieldPattern.load
└── mesh.mat, mesh_mesh1.mat, mesh_mesh2.mat, mesh_impedance.mat, mesh_current.mat
                         ← the solver's intermediate files (radiation_algorithm)
```

The impedance matrix file grows as N² (N = RWG unknowns): about 16 MB for N = 1000.
Runs are never deleted by the application.

### run.json

```json
{
  "run_format_version": 1,
  "status": "completed",
  "started": "2026-12-01T14:39:47+01:00",
  "finished": "2026-12-01T14:39:54+01:00",
  "duration_s": 6.58,
  "solver": {"package": "harmolab", "version": "0.0.1",
             "git_commit": "3bbac1e…", "git_dirty": false},
  "inputs": {"mesh": {"path": "…", "size": 3127, "sha256": "…"},
             "ports": [ … as in project.json … ],
             "study": { … as in project.json … }},
  "error": null,
  "results": {
    "frequency": 75000000.0,
    "n_unknowns": 39,
    "n_triangles": 40,
    "ports": [{"name": "feed",
               "voltage": {"re": 1.0, "im": 0.0},
               "current": {"re": 0.00909, "im": -0.00484},
               "impedance": {"re": 85.70, "im": 45.59},
               "power": 0.004547, "reactive_power": 0.002419,
               "s11": {"re": 0.338, "im": 0.222}}],
    "far_field": {"radiated_power": 0.004548, "max_directivity": 1.65,
                  "theta_max_deg": 38.0, "phi_max_deg": 0.0}
  }
}
```

- `status`: `running` (written when the run is prepared), then `completed`, `failed` (with
  `error`) or `stopped` (stopped by the user, or the window closed during the run).
- `inputs` is a **copy** of the `mesh`, `ports` and `study` entries of `project.json`, taken
  when the run starts: the run computes that copy, whatever is changed in the project while
  it runs. A result is shown as *outdated* when `inputs` differs from the project's current
  entries.
- `solver` records the code that computed the result: the version of `harmolab`, and, when it
  runs from a git clone (`pip install -e .`), the commit and whether `harmolab/` had
  uncommitted changes.
- Per port: Z_in = v/i (with several ports driven together, the active impedance), the
  power P = ½ Re(v i*) and Q = ½ Im(v i*), S11 with the study's Z0. Complex values are
  `{"re": …, "im": …}`; a value that is not finite (Z_in when i = 0) is written `null`.
- `far_field`: P_rad (W, the integral of the radiation intensity over the sphere) and the
  maximum directivity (linear) with its direction on the 2° grid. Runs made before the far
  field was computed have neither this entry nor `far_field.npz`: their pattern is not offered.
- `run_format_version` changes, like `format_version`, with any change of the fields
  (an added, optional entry such as `far_field` keeps it).

### How the window runs the solver

`prepare_run` (interface/core/simulation.py) checks the project and creates the folder with
`status: "running"`; the window then starts `python -m interface.core.run_worker <run folder>`
(working directory: the run folder), which calls `execute_run`. The solver's output is read
line by line into the console. Stopping kills that process and records `stopped`.

---

## Versioning

- Adding, removing or renaming a field, or changing the meaning of a value, means
  `format_version` + 1.
- A newer application converts older files when it opens them (a migration function
  per version step); it writes the new version only when the user saves (in practice, at
  the next change, since every change is saved).
- An application never opens, and never writes, a file whose version is higher than
  the one it knows.

| Version | Change |
|---------|--------|
| 1 | `name`, `created`, `modified`, `units`, `mesh` (milestone 2). |
| 2 | Adds `ports` and `study` (milestone 3). A version 1 file is read as `"ports": []`, `"study": null`. |

## Not in version 2

- Port types other than the one-edge delta gap (cut of edges, enhanced gap of Ding et al.),
  lumped loads, lossy conductors: `type` values or fields of a later version.
- Several studies, frequency sweeps, scattering (plane wave), characteristic modes,
  far field and radiation patterns: later milestones, later versions.
- Several meshes: `mesh` would become a list, which is a new format version.
