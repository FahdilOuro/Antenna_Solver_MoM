---
html_theme.sidebar_secondary.remove: true
---

# Antenna Solver MoM

:::{only} not lang_fr
```{raw} html
:file: _html/hero.en.html
```
:::

:::{only} lang_fr
```{raw} html
:file: _html/hero.fr.html
```
:::

The solver began as a translation of the MATLAB code of S. N. Makarov's *Antenna and EM Modeling
with MATLAB* {footcite:p}`makarov2002` and has since been extended: higher-order and singular
quadrature for the impedance matrix, GPU assembly, multi-port gap sources, lossy conductors,
characteristic mode analysis and a reduced multiport model for optimisation.

## How a simulation flows

Every stage writes its result to disk, so a later stage can be re-run without recomputing the earlier
ones. Click a box to open its page.

:::{only} not lang_fr
```{raw} html
:file: _html/pipeline.en.html
```
:::

:::{only} lang_fr
```{raw} html
:file: _html/pipeline.fr.html
```
:::

## Find your way

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} {fas}`book-open` Understand
:link: theory/index
:link-type: doc

How the solver works: from Maxwell's equations to the EFIE, RWG basis functions, the impedance
matrix and its singular integrals, characteristic modes.
:::

:::{grid-item-card} {fas}`play` Use
:link: getting-started/index
:link-type: doc

Install, run a first antenna, then the user guide: meshing, feeds, frequency sweeps, port
impedance, patterns, characteristic modes, GPU.
:::

:::{grid-item-card} {fas}`code` Develop
:link: developer-guide/index
:link-type: doc

Architecture, data flow, which file to change for which evolution, the tests to run, and the
API reference generated from the code.
:::
::::

## What the solver computes

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Radiation
:link: user-guide/radiation
:link-type: doc

Feed one or several ports (enhanced gap or delta gaps, a complex voltage per port, see the {doc}`ports <user-guide/ports>`) and get the currents, the
input impedance and the input power. Lumped R, L, C loads and lossy conductors are supported.
:::

:::{grid-item-card} Scattering
:link: user-guide/scattering
:link-type: doc

Illuminate a structure with a plane wave of given direction and polarisation and get the induced
currents.
:::

:::{grid-item-card} Frequency sweeps
:link: user-guide/frequency-sweep
:link-type: doc

Impedance matrices for a whole band assembled in one pass (CPU or CUDA GPU); input impedance and
reflection coefficient of every port (all ports driven together), Smith charts, bandwidth.
:::

:::{grid-item-card} Fields and patterns
:link: user-guide/fields-and-patterns
:link-type: doc

Near and far fields, 3D directivity patterns, polar cuts, circular polarisation (RHCP/LHCP).
:::

:::{grid-item-card} Characteristic modes
:link: user-guide/characteristic-modes
:link-type: doc

Eigenvalues, characteristic angles, modal significance, modal currents and far fields, mode
tracking across frequency, numerical health reports.
:::

:::{grid-item-card} Optimisation
:link: user-guide/optimisation
:link-type: doc

Exact reduction of the MoM system to its ports, gain bounds, optimal reactive loads, Bayesian
search, matching networks with real components.
:::
::::

```{admonition} About this documentation
:class: note

This is version 0.1 of the site: the structure is in place and pages are being written one by one.
Each page shows its status at the top, {bdg-secondary-line}`Planned` pages contain the outline of
what they will cover. The state of every solver feature, including the known issues, is listed in
{doc}`validation/feature-status`.
```

```{footbibliography}
```

```{toctree}
:hidden:
:maxdepth: 2

getting-started/index
theory/index
user-guide/index
developer-guide/index
api/index
validation/index
examples/index
bibliography
```
