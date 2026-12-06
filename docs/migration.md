# Coming from the C++ SPIRE

The port reads and writes SPIRE's own files. With the `exact` engine it reproduces SPIRE's numbers bit for
bit (on x86-64 Linux, where the reference was built). You can therefore switch to it, and switch back,
in the middle of a project.

## What carries over unchanged

- **Parameter files** (`write_parameters` / `read_parameters` text format), in both directions.
- **`global_settings.conf`**: the same keys and the same parsing.
- **Text exports**: the grid, surface points, topological networks, width distributions and the
  max-radius-covering transform, byte for byte.
- **Batch outputs**: `<prefix>_00000.png` …, `<prefix>_summary.txt` in `human` or `csv` format,
  `<prefix>_faulty.txt`.
- **Lookup tables** from `get_channel_proportions`.
- **CGAL surface areas**, if the kernels are built with `--features cgal`: the same reconstruction, within
  CGAL's own run-to-run variation (see [the engines](engines.md#exact-spires-algorithm)). Without CGAL,
  the port gives the voxel-face areas of a SPIRE build without CGAL, and the app shows the same warning.

## Programs

| C++ | Port |
|---|---|
| `SPIRE` (Qt GUI) | `spire-gui` (PySide6). The same tabs, controls, ranges, defaults and tooltips. |
| `SPIRE_batch_tool` | `spire-batch-compat`, with identical options and outputs, or `spire batch` for the newer interface (parallel jobs, `--sweep NAME=VALUES`). |
| `get_channel_proportions` | `spire tables` |
| precompiled Windows binaries | the PyInstaller app folder for Windows, macOS and Linux ([development](development.md#app-bundles)) |

`spire-batch-compat` has two differences from the C++ tool:

- A missing option value or a malformed number is an error. The C++ tool crashed instead.
- `--engine` and `--seed` are new.

## Behaviour kept from SPIRE

The `exact` engine copies SPIRE's quirks, because results must match:

- distances in the voxel distance transform saturate;
- `set_n_points_z_to_unitcell` writes `dy`;
- a z resolution of 0 or less is set to 50, and an error is raised;
- random batches treat any distribution code in (−1, 1) as uniform and exactly 1 as normal (a misplaced
  bracket in the C++);
- the compatibility CLI's `--filled_channels` check counts numbers, not pairs.

A few C++ behaviours were undefined. The port replaces them with defined ones:

- **A descending batch range** (`1:0:-0.25`). The C++ subtracts the negative step and never ends; the
  port counts down. A zero step, or a step that points away from the end, is an error.
- **Any other random-batch distribution code** (neither in (−1, 1) nor exactly 1). The C++ uses an
  uninitialised value; the port raises `ValueError`.
- **A percolation threshold of a channel that never percolates.** The C++ returns an uninitialised value.
  The port returns the value that the reference build produced in all golden cases (0 for the first
  channel) and warns.
- **`get_parameter` with an unknown name, or `membrane_width` without a membrane at distance 0.** The C++
  is undefined; the port returns NaN and warns.

## Differences in the app

- **UC scale z** can be edited for Lonsdaleite. In SPIRE this control is never enabled, because it checks
  for a surface type "Wurtzite" that does not exist.
- **Batch creation** works on a copy of the parameters. In SPIRE, a batch changed the parameters shown in
  the window while it ran.
- **Background work.** SPIRE used four threads that shared the parameters without locks. The port runs
  one worker per task (projection, measurement, batch, export) on a snapshot of the parameters, so
  changing a control during a computation is safe. The Ready/Busy indicators and autoupdate behave as
  before. Long jobs can be stopped.
- **Printed parameters.** The legend under a saved image uses SPIRE's layout. The glyphs come from the
  system's default font, so they can look slightly different.
- **New controls:**
  - the engine selector and the continuous projection mode;
  - the difference view;
  - in Export: the network, the width distribution, the max-radius-covering transform and the 3D model.
- **Random seeds.** Post-processing noise and grains still use the clock by default. The library and
  the command lines accept a seed, which makes them reproducible.
