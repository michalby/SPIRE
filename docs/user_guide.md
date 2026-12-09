# SPIRE-py user guide

SPIRE-py computes projections of slices through triply periodic surfaces. It is the Python (+ Rust)
port of [SPIRE](https://github.com/tohain/SPIRE). It has three front ends: a desktop app, the `spire`
command line and a Python library. All three share the same parameters, parameter files and engines.

- [Installing](#installing)
- [The desktop app](#the-desktop-app)
- [The `spire` command line](#the-spire-command-line)
- [The `spire-batch-compat` command line](#the-spire-batch-compat-command-line)
- [The Python library](#the-python-library)
- [Parameters](#parameters)
- [Settings file](#settings-file)

See also [the engines](engines.md), [coming from the C++ SPIRE](migration.md) and
[benchmarks](benchmarks.md).

## Installing

**App bundle.** Download the `SPIRE` folder for your system and run `spire-gui` (on Windows,
`spire-gui.exe`; on macOS, `SPIRE.app`). The same folder contains the `spire` command line. Nothing
else is needed.

**From source** (Python 3.10 or newer, and a Rust toolchain for the fast kernels):

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install maturin
```

```bash
.venv/bin/maturin develop --release -E gui,continuous
```

For SPIRE's CGAL surface areas, install the CGAL headers, GMP and MPFR (`apt install libcgal-dev`,
`brew install cgal`) and add `--features cgal` to the `maturin` command. Without them, areas use the
voxel-face count, as a SPIRE build without CGAL does.

The extras are optional:

- `gui` adds PySide6 for the desktop app.
- `continuous` adds scikit-image, trimesh and fast-simplification for the continuous engine and 3D export.

Without the Rust kernels the package still works, using slow pure-Python fallbacks (it warns once).

## The desktop app

Start it with `spire-gui`, or `python -m spire.gui`:

- `--config FILE` reads another settings file (default: `global_settings.conf` in the current folder;
  the app bundle falls back to its own copy).
- `--params FILE` opens a parameter file.

The window follows the macOS layout of a document app: a toolbar (Open, Save Image, Image + Params,
3D Model, Compute, Auto Update, Float), the projection as the main canvas, and an inspector on the right with
the tabs **Parameters**, **Measure**, **Batch**, **Effects** (SPIRE's Post Processing) and **Export**. About
and the licences are in the Help menu. Shortcuts: ⌘O opens parameters, ⌘S saves the image, ⇧⌘S saves the
image and its parameters, ⌘R computes the projection, ⇧⌘F floats it. Auto Update is on by default.

| Tab | What it does |
|---|---|
| **Parameters** | Structure type, unit-cell scales, level set or volume proportion, slice size, position and orientation (*hkl*), resolution, membranes and filled channels. The image updates automatically unless you turn autoupdate off. |
| **Measure** | Channel volumes, membrane areas, percolation thresholds and the topological network, per primitive unit cell or per slice. |
| **Batch** | Lists `1,2,3` or ranges `start:stop:step` for any parameter. Writes `<prefix>_<n>.png` and `<prefix>_summary.txt`, optionally with the parameters printed under each image. |
| **Effects** | Gaussian blur, grains and Gaussian noise on the displayed image, applied in that order, then inversion. |
| **Export** | The voxel grid, channel surface points, topological network, width distribution and max-radius-covering transform as text files, and a 3D model of the solid (STL, OBJ, PLY, GLB, OFF). |

Controls that SPIRE does not have:

- **Engine:** `exact` or `continuous` (see [the engines](engines.md)), and for `continuous` the projection
  mode (count, supersample, ray).
- **Difference view:** computes both engines and shows the absolute difference of their projections.
- **Export → 3D model:** voxel size, smoothing, decimation and the smallest piece to keep.
- **Layer stack** (replaces SPIRE's membrane table and "Fill in projection" boxes): the channels and
  membranes in the order they lie across the surface, each with its distance, width and a Fill box, and a
  cross-section strip drawn to scale. **+** adds a membrane on either side, or a pair at ±d; **−** removes
  the selected one (the main membrane at d = 0 stays). Overlapping membranes are flagged.
- **Save Image + Parameters:** one save panel writes `NAME.png` and `NAME.txt`.
- **Float in Own Window** (⇧⌘F, under the image): moves the projection into a frameless window that stays on
  top of other apps, for example over a micrograph. Drag it to move, drag its edges to resize (the aspect
  ratio is kept unless you turn it off), use the arrow keys to nudge it by 1 px (⇧: 10 px). Hovering shows
  the blend mode, the opacity (0–100 %) and the size on screen in points and pixels, with screen pixels per
  image pixel. Right-click for preset opacities, Actual Size, an exact width, smooth scaling and click-through
  (clicks go to the app below; turn it off in the Window menu, ⇧⌘T). It updates with Compute Projection and
  Autoupdate; closing it (or Esc) puts the image back. Blend modes: **Normal** (opacity), **Multiply**
  (darkens what is behind by the projection: exactly `I·B` at 100 %) and **Screen** (lightens: exactly
  `1−(1−I)(1−B)`). These are the modes a window's transparency can give exactly; others such as Overlay or
  Difference would need to capture the screen behind the window.
  To **rotate** it freely, drag the round handle that appears inside the image when you hover it, or
  ⌥-drag anywhere on the image (⇧ snaps to 15°); you can also rotate two fingers on the trackpad or press
  ⌥← / ⌥→ (1°, with ⇧ 10°). Right-click has Rotate 90° Left/Right and Reset Rotation. The image keeps its size and centre; the window
  becomes its bounding box with transparent corners, and the size readout gives the image's own size and
  the angle.
- **Orientation sketch:** shows the polygon where the slice plane, at its position, really cuts the unit
  cell (SPIRE draws a square turned to the slice orientation).
- **Resolution:** up to 10000 points in x and z (SPIRE: 600 and 250). Before a projection that would need
  more than half of the computer's memory, the app asks first. Spin-box arrows apply at once; the slice
  thickness, height, width and position step by 1.

The status bar shows the unit cell, the orientation, the pixel size, a colour legend for the base
vectors and a Ready/Busy indicator each for projections and measurements. Long jobs run in the
background and can be stopped.

## The `spire` command line

`spire COMMAND --help` lists every option. Every command that builds a structure takes the same
options:

- `--params FILE`: a parameter file saved by the GUI.
- `--set NAME=VALUE`: one parameter; repeatable. `membranes` and `filled_channels` take comma-separated lists.
- `--resolution NX,NZ`: voxels across the width and along the view.
- `--config FILE`: a settings file.

The `project`, `batch` and `measure` commands also take:

- `--engine exact|continuous`
- for the continuous engine: `--projection count|supersample|ray`, `--samples N` and `--grid spire|centered`.

| Command | Does |
|---|---|
| `spire project -o out.png` | One image (`.png`, `.pgm`, or `.npy` for the raw float projection). `--invert`, `--scaling LIN\|LOG`, `--save-params FILE`, and post-processing with `--grains`, `--blur`, `--noise` and `--seed`. |
| `spire batch --sweep NAME=VALUES …` | Many images. Ordered mode takes lists and ranges, and the last parameter changes fastest. Random mode (`--mode random -N 100`) draws `0,lo,hi` uniform or `1,mu,sigma` normal values. `-j 4` runs four processes. Writes `<prefix>_00000.png` … and `<prefix>_summary.txt`. |
| `spire measure volume area percolation network` | Prints the measurements (`--slice` for the slice instead of the primitive unit cell; `--area cgal\|voxel` to choose the area method, by default CGAL when available). |
| `spire export grid\|surface-points\|network\|width-dist\|mrct` | Text exports in SPIRE's formats (exact engine). |
| `spire mesh -o model.stl` | A closed triangle mesh of the solid, or with `--surface` the open surface. Options: `--voxel`, `--smooth`, `--keep` and `--min-piece`. |
| `spire tables` | Regenerates the volume-proportion lookup tables (`get_channel_proportions`). |
| `spire postprocess FILES` | Grains, blur and noise on existing PNGs. Overwrites the files unless `-o` is given. |

Examples:

```bash
spire project --set struct_types=0 --set miller_h=1 --set miller_k=1 --set membranes=0,0.05 --invert -o g110.png
```

```bash
spire batch --set struct_types=1 --sweep miller_l=1:3:1 --sweep slice_position=0:0.5:0.25 --prefix out/d -j 4
```

```bash
spire mesh --params g110.txt --smooth 10 --keep 0.3 -o g110.glb
```

Post-processing noise, grains and random batches use the clock as their seed, as SPIRE does.
`--seed N` makes them reproducible.

## The `spire-batch-compat` command line

This is SPIRE's `batch_tool`, option for option, for existing scripts. Its options are
`--membranes`, `--filled_channels`, `--resolution`, `--fn_prefix`, `--mode`, `--N`, `--skip`,
`--post_processing`, one option per parameter, and so on. The outputs are byte-identical to the C++
tool. It also accepts `--engine` and `--seed`. Run it without arguments for its help.

## The Python library

```python
from spire import Params, project, measure_slice
from spire import imaging as I
from spire.engines.continuous import Options
from spire.core.paramfile import read_parameters, write_parameters

p = Params()
p.set_type(0)                      # 0 Gyroid, 1 Diamond, 2 Primitive, 3 Lonsdaleite, 4 I-WP, 5 β-M, 6 Σ⁺
p.set_hkl(1, 1, 0)
p.set_membranes([0, 0.05])         # pairs of (distance, width)
p.set_n_points_x(150)
p.set_n_points_z(75)

res = project(p)                   # exact engine: the same numbers as SPIRE
I.write_png(res.image(invert=True), "gyroid_110.png")

smooth = project(p, "continuous", options=Options(mode="ray", samples=4))
m = measure_slice(p, "volume")     # also "area" (area="cgal"/"voxel"), "percolation", "network"
print(m.volumes)

write_parameters(p, "gyroid_110.txt")
q = read_parameters("gyroid_110.txt")
```

`res.projection` is the raw `float32` projection `(ny, nx)`. With the exact engine, `res.grid`,
`res.channel` and `res.dist2` hold SPIRE's voxel arrays. Those arrays use SPIRE's flat layout
`z + x·nz + y·nz·nx`, and `res.shape3` gives `(ny, nx, nz)`. Batches are in `spire.batch`
(`BatchCreation`, `plan_ordered`, `plan_random` and `run_tool_jobs`); post-processing is in
`spire.imaging`.

## Parameters

| Name | Meaning |
|---|---|
| `struct_types` | 0 Gyroid, 1 Diamond, 2 Primitive, 3 Lonsdaleite, 4 I-WP, 5 β-M rods, 6 Σ⁺ rods |
| `uc_scale_ab`, `uc_scale_c` | unit-cell scale in the plane and along *c* (*c* only for Lonsdaleite) |
| `surface_level`, `vol_prop` | level-set value *c*, or the volume proportion of the first channel (through SPIRE's tables) |
| `slice_width`, `slice_height`, `slice_thickness`, `slice_position` | slice size, and position along the normal, in unit-cell lengths |
| `miller_h`, `miller_k`, `miller_l` | slice orientation |
| `membrane_width` | width of the membrane at distance 0 |
| `membranes` | further membranes as `distance,width` pairs |
| `filled_channels` | one flag per channel and membrane (channel, membrane, channel, …): 1 fills it in the projection |

Parameter files are SPIRE's text format and can be read by both the C++ SPIRE and the port.

## Settings file

`global_settings.conf` is read by the GUI, by `--config` and by `GlobalSettings.load`. Its keys are
SPIRE's:

- `res_measure_vol`, `res_measure_area`, `res_measure_perc`: the resolution of each measurement; −1 means
  "use the GUI resolution".
- `level_min_width`: the shell width of the exact engine's membrane.
- the base-vector colours of the overlay.

The compatibility batch CLI ignores the file, as the C++ tool does: the C++ tool looks for a misspelled
file name, `global_settins.conf`.
