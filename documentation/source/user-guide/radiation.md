# Radiation: feeding an antenna

{.mom-status}
{bdg-secondary-line}`Planned` Outline of a future page.

**This page will cover**

- `radiation_algorithm(path, frequency, ports, voltages, ...)` step by step and every parameter:
  the port specifications (`EnhancedGap`, `DeltaGapCut`, `DeltaGapEdge`, see {doc}`ports`), one
  complex voltage per port, `show`, `save_image`, `use_gpu`, and the options for lumped loads and
  lossy conductors.
- Multi-port feeding with amplitudes and phases (example: the 4-port circularly polarised CubeSat).
- What the function returns and writes: a `RadiationResult` (`frequency`, `z_matrix`, `voltage`,
  `current`, `surface_current_density`, and one `PortResult` per port: voltage, current, input
  impedance, active and reactive power).
- Reading the console output and the surface-current plot.
