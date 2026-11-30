# Examples

{.mom-status}
{bdg-info}`Draft` The three notebooks were run on 2026-11-30, unchanged, with the solver of commit `b7c1305` (Windows 11, Python 3.12.9, no GPU); the results quoted below are their outputs. Awaiting review.

The example notebooks are in the
[`examples/`](https://github.com/FahdilOuro/harmolab/tree/main/examples) folder of the repository.
They are stored without their outputs: run them to see the figures. Each one runs from its own
folder and writes its files in a `data/` folder there; it needs HarmoLab and Jupyter
({doc}`../getting-started/installation`). On the checking machine each took about a minute and a
half.

```{list-table}
:header-rows: 1
:widths: 22 40 38

* - Notebook
  - What it shows
  - Result on the checking machine
* - [`strip_dipole/strip_dipole.ipynb`](https://github.com/FahdilOuro/harmolab/tree/main/examples/strip_dipole)
  - A strip dipole, 2 m × 20 mm, fed by a delta gap; input impedance and reflection coefficient from
    60 to 90 MHz, compared with a CST simulation of the same strip.
  - Minimum of $S_{11}$: −15.1 dB at 71.0 MHz (CST: −14.8 dB at 70.6 MHz).
* - [`cma_loop/loop_cma.ipynb`](https://github.com/FahdilOuro/harmolab/tree/main/examples/cma_loop)
  - Characteristic modes of a 480 mm × 240 mm rectangular loop: eigenvalues, characteristic angle
    and modal significance of six modes from 100 to 300 MHz, modal currents and far fields at 200 MHz.
  - Six modes tracked over the band, with their currents and patterns.
* - [`plate_scattering/plate_scattering.ipynb`](https://github.com/FahdilOuro/harmolab/tree/main/examples/plate_scattering)
  - A 1 m × 1 m plate lit at normal incidence by a plane wave at 600 MHz: induced current and
    monostatic radar cross section.
  - 16.71 dBsm, against 17.02 dBsm for physical optics ($4\pi A^2/\lambda^2$).
```

## Validation studies

The studies the documentation relies on are in
[`validation/`](https://github.com/FahdilOuro/harmolab/tree/main/validation):

- `cma_sphere/`: characteristic modes of a PEC sphere against the analytical solution, see
  {doc}`../theory/characteristic-modes`;
- `outer_order_study.py`: convergence of the quadrature of the impedance matrix, see
  {doc}`../theory/numerical-integration`.
