# Examples

Three notebooks, stored without their outputs: run them to see the figures.

| Folder | What it shows |
|---|---|
| [`strip_dipole/`](strip_dipole/) | A 2 m strip dipole fed by a delta gap: input impedance and S11 from 60 to 90 MHz, compared with CST. |
| [`cma_loop/`](cma_loop/) | Characteristic modes of a 480 × 240 mm rectangular loop: eigenvalues over 100–300 MHz, modal currents and far fields. |
| [`plate_scattering/`](plate_scattering/) | A 1 m plate lit by a plane wave at 600 MHz: induced current and monostatic RCS, compared with physical optics. |

To run them:

```bash
python -m pip install harmolab notebook
cd examples/strip_dipole
jupyter notebook
```

Each notebook writes its intermediate files in a `data/` folder next to it (not tracked by git).
Results obtained on the checking machine: see the
[Examples page](https://fahdilouro.github.io/harmolab/examples/index.html) of the documentation.
