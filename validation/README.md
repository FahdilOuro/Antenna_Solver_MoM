# Validation studies

Studies the documentation relies on, kept here so that anyone can run them again from a clone.

- [`cma_sphere/`](cma_sphere/): characteristic modes of a PEC sphere against the analytical
  solution (report in `sphere_validation_report.md`, in French). Cited in the theory page
  *Characteristic modes*.

  ```bash
  cd validation/cma_sphere
  python generate_sphere_mesh.py --icosphere
  python sphere_validation.py --mesh sphere_shell_icosphere.msh --n-modes 16
  ```

- [`outer_order_study.py`](outer_order_study.py): convergence of the quadrature of the impedance
  matrix with the order of the outer rule. Cited in the theory page *Numerical integration*.

  ```bash
  python validation/outer_order_study.py
  ```

Files they write (`data/`, `.msh`) are not tracked by git.
