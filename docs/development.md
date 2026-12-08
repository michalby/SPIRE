# Development

## Layout

```
python/spire/              the package
  params.py, config.py     parameters (SPIRE's setters, clamps and messages), global_settings.conf
  core/                    lattice and orientation, level sets, lookup tables, image output, parameter files
  engines/exact/           port of surface_projection::compute_projection
  engines/continuous/      distance-field engine, projection modes, measurements, meshing
  measure/                 SPIRE's measurements and text exports
  batch.py, imaging.py     batch creation; post-processing with img_manip semantics
  rng.py                   libstdc++ mt19937 and distributions, for seeded parity with the C++
  tablegen.py              get_channel_proportions
  cli/                     spire, spire-batch-compat
  gui/                     PySide6 app (window, workers, rendering, orientation sketch, tooltips)
  _reference/              slow pure-Python twins of the Rust kernels
rust/spire-kernels/        PyO3 crate: voxel levels, EDT, thinning, max-radius covering, series surfaces
tests/unit, tests/parity   unit tests; comparisons with golden data from the C++ build
tests/bench                opt-in performance budgets
tools/codegen, tools/golden  generated tables and tooltips; the golden-data harness
packaging/                 PyInstaller spec
src/, ext_libs/            the original C++ SPIRE, unchanged (reference only)
```

## Building and testing

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install maturin
```

```bash
.venv/bin/maturin develop --release -E dev,continuous,gui
```

```bash
.venv/bin/python -m pytest
```

Add `--features cgal` to `maturin develop` to build the CGAL surface-area shim
(`rust/spire-kernels/cgal/afsr.cpp`). It needs the CGAL headers (5.6 or 6.x), GMP and MPFR; `CGAL_INCLUDE_DIR`
and `CGAL_LIB_DIR` point to non-standard locations (Homebrew: `$(brew --prefix)/include` and `/lib`).
The CGAL parity tests skip without it.

Checks that must pass before a commit:

```bash
.venv/bin/ruff check python tests tools
```

```bash
.venv/bin/mypy
```

```bash
cargo clippy --manifest-path rust/spire-kernels/Cargo.toml --all-targets -- -D warnings
```

```bash
cargo clippy --manifest-path rust/spire-kernels/Cargo.toml --all-targets --features cgal -- -D warnings
```

```bash
cargo test --manifest-path rust/spire-kernels/Cargo.toml --release
```

The GUI tests run offscreen (`QT_QPA_PLATFORM=offscreen`). On a headless Linux machine, Qt needs
`libegl1`, `libgl1`, `libxkbcommon0`, `libfontconfig1` and `libdbus-1-3`. Some tests are slow; they run
when `SPIRE_SLOW=1` is set. For the benchmarks, see [benchmarks.md](benchmarks.md).

## Generated code

- `python/spire/core/_fourier_tables.py` and `rust/spire-kernels/src/fourier_tables.rs`, from
  `src/level_sets.cpp`.
- `python/spire/core/_volume_tables.py`, from `src/surface_areas_tables.hpp`.
- `python/spire/gui/tooltips.py`, from `src/sp_gui_tooltips.h` (`tools/codegen/gen_tooltips.py`).

Each generator has a `--check` mode, and a unit test fails when the output is stale.

## Golden data

`tests/parity/golden/` holds outputs of the unchanged C++ sources. [`tools/golden/`](../tools/golden/README.md)
builds a small harness from them; it needs GMP, OpenBLAS, libpng and Boost headers, but not Qt. Its
scripts (`make_golden.py`, `make_random_golden.py`, `make_batch_golden.py`, `make_gui_golden.py`)
regenerate the data. For `make_cgal_golden.py`, configure the harness with `-DGOLDEN_USE_CGAL=ON`. The
CI job `golden` checks that the committed files can be reproduced.

## CI

`.github/workflows/ci.yml` runs only when started by hand (Actions → CI → Run workflow). It runs:

- lint and mypy;
- clippy and rustfmt;
- the tests on Linux, macOS and Windows;
- the golden-data rebuild.

The `release` input also builds the wheels and the app bundles. The Linux jobs build the kernels with
CGAL; macOS and Windows build without it.

## App bundles

`packaging/spire.spec` builds one folder, `dist/SPIRE/`, with the windowed app `spire-gui` and the
`spire` command line. On macOS it also builds `SPIRE.app`.

```bash
.venv/bin/pip install pyinstaller
```

```bash
.venv/bin/pyinstaller packaging/spire.spec --noconfirm
```

To share the macOS app, pack it into a drag-and-drop disk image (SPIRE.app, a shortcut to
Applications and `packaging/READ_ME_FIRST.txt`). The script ad-hoc signs the app and prints the path
of `dist/SPIRE-<version>-<sha>-macOS-<arch>.dmg`:

```bash
packaging/make_dmg.sh
```

Build on each target system; PyInstaller does not cross-compile. The Linux folder is about 340 MB
(about 136 MB as `.tar.gz`), mostly Qt, SciPy and scikit-image. A bundled app started outside a folder
that contains `global_settings.conf` uses its bundled copy of the file.

## Wheels

```bash
.venv/bin/maturin build --release
```

This builds an abi3 wheel (CPython 3.10+) that includes the Rust kernels.
