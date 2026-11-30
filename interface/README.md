# interface/ — front end

This folder holds the **front end** (user interface) of Antenna Solver MoM.

Milestone 1 is done: a main window (`gui/`) that imports a Gmsh `.msh` file (`core/`) and shows it
in a 3-D view, with a light/dark theme. Milestone 2 adds projects (format below).

The electromagnetic solver itself (MoM / RWG pipeline, characteristic modes, optimisation tools)
lives in [`../harmolab/`](../harmolab/); the front end calls the solver and does not reimplement any of
its physics.

Repository layout:

```
Antenna_Solver_MoM/
├── harmolab/      ← MoM solver (Python package, imported as `harmolab.*`)
├── interface/   ← front end (this folder)
├── test/        ← test suite
└── data/        ← meshes and intermediate results
```

# Project format — `project.json`

Every "project" is a **directory** on disk:

```
my_project/
├── project.json   ← metadata describing the project
└── meshes/        ← copies of the imported mesh files
```

`project.json` is the **single source of truth** describing what is in the project.
The application must be able to reconstruct the full editing state of the project from
this file plus the files it references, with no other hidden state.

This concerns the *project* only. Preferences of the application (theme, recent
projects, window layout) are stored with `QSettings`, outside the project, and are
not part of the format.

The directory may also contain a `.project.lock` or other runtime artifacts; the
format does **not** prescribe them.

---

## Schema — version 1

A project with a mesh:

```json
{
  "format_version": 1,
  "name": "Plate antenna — baseline",
  "created": "2026-11-17T14:32:11+01:00",
  "modified": "2026-11-17T15:07:42+01:00",
  "units": "SI",
  "mesh": {
    "path": "meshes/phase7_plate_baseline.msh",
    "size": 32159,
    "sha256": "42794fe01c7ef01df40ff96cf084a6a61b74223884de20778550dc37e5a78a68"
  }
}
```

A project just created, before any mesh is imported:

```json
{
  "format_version": 1,
  "name": "New project",
  "created": "2026-11-17T14:32:11+01:00",
  "modified": "2026-11-17T14:32:11+01:00",
  "units": "SI",
  "mesh": null
}
```

### Fields

All keys are **required** (a key is never omitted; "no mesh" is `null`, not a missing key).

| Field | Type | Rule |
|-------|------|------|
| `format_version` | integer | `1` for this schema. JSON `true`/`false` and `1.0` are not accepted. |
| `name` | string | Display name, not empty (after removing surrounding spaces). Free text, accents allowed. Independent of the directory name: renaming or moving the directory does not change it, and the two may differ. |
| `created` | string | Date and time of creation, ISO 8601 **with UTC offset**, to the second (`2026-11-17T14:32:11+01:00`). Written once, never changed. |
| `modified` | string | Same format. Set to the current time on **every save**. |
| `units` | string | Only `"SI"` in version 1 (see [Units](#units)). |
| `mesh` | object or `null` | The mesh of the project, or `null` if none has been imported yet. |
| `mesh.path` | string | Path of the copied file, see [Mesh path](#mesh-path). |
| `mesh.size` | integer | Size of that file in bytes, ≥ 0. |
| `mesh.sha256` | string | SHA-256 of that file: 64 characters, lowercase hexadecimal. |

### Units

`"SI"` means every quantity of the project is in SI units, with no conversion. For the
mesh, the coordinates of the `.msh` file are read as **metres** (this is what
`interface/core/mesh_model.py` assumes). A geometry drawn in millimetres in Gmsh must
be scaled before import, otherwise the antenna is 1000 times too large. A scale or
unit field for the mesh would be a new format version.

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
- The application creates the directory, `meshes/`, and `project.json` with
  `"mesh": null` and `created` = `modified` = now.

### Importing a mesh into a project

- The source file is read first (`load_msh`). If it is not a valid mesh, nothing is
  copied and the project is unchanged.
- The file is **copied** into `meshes/`, keeping its name. The project never refers to
  a file outside its directory, so it can be moved, zipped or sent as one folder.
- Name collision in `meshes/`: if the file there has the same SHA-256, it is reused;
  otherwise the copy gets a suffix (`plate_2.msh`, `plate_3.msh`, …). An existing
  file is never overwritten.
- In version 1 a project has one mesh: importing another one replaces the `mesh`
  entry. The previous file stays in `meshes/` (nothing is deleted), it is simply no
  longer referenced.
- `size` and `sha256` are computed from the copy, at import time only.

### Opening a project

Opening **never writes** `project.json`. The checks below are made in this order.

**Refused** (the project is not opened, the message says why):

1. `project.json` is missing, is not UTF-8, or is not valid JSON, or its top level is not an object.
2. `format_version` is missing or not an integer.
3. `format_version` > 1: "created by a newer version of the application". The file
   is not modified, so the newer version can still open it.
4. `format_version` < 1: invalid.
5. A required key is missing, or a key is **unknown** (at the top level or in `mesh`).
   Since every new field means a new format version, an unknown key in a version 1
   file means the file is damaged. Ignoring it would also lose it silently at the
   next save.
6. A value has the wrong type or breaks its rule (table above), including `units` other than `"SI"`.
7. `mesh.path` breaks the [path rules](#mesh-path) or the file does not exist.
8. The mesh file exists but is not a valid mesh (`load_msh` fails).

**Warning, then opened** (`Project.open()` returns the message in `project.warnings`;
the main window prints it in its console):

- The mesh file's size or SHA-256 differs from `mesh.size` / `mesh.sha256`: the file
  was changed outside the application. The size is compared first (fast); the SHA-256
  is computed only if the size matches. The stored values are **not** updated: to
  accept the new file, the user imports it again. The warning therefore comes back at
  each opening until then.

### Saving a project

- Encoding UTF-8, accents written as they are (`ensure_ascii=False`), 2-space
  indentation, keys in the order of the schema, newline at the end of the file.
- `modified` is set to the current time; the other fields are written as they are in memory.
- Atomic write: the content goes to a temporary file in the project directory
  (`project.json.<random>.tmp`, so two saves never collide), then replaces
  `project.json` in one operation. A crash during the save leaves the previous file intact.

---

## Versioning

- Adding, removing or renaming a field, or changing the meaning of a value, means
  `format_version` + 1.
- A newer application converts older files when it opens them (a migration function
  per version step); it writes the new version only when the user saves.
- An application never opens, and never writes, a file whose version is higher than
  the one it knows.

## Not in version 1

- `solver_version`, `git_commit`: they describe how a *result* was computed, so they
  belong with the runs (simulation milestone), not with the project itself.
- Several meshes: `mesh` would become a list, which is a new format version.
- Results, ports, excitations, studies: later milestones, later versions.
