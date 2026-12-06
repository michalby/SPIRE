# SPIRE → Python (+ Rust) porting plan

This plan covers porting **all** of SPIRE (C++/Qt, ~13 k lines in `src/`) to a Python package with a
small Rust extension. The port has two projection engines:

* **`exact`**: produces the same numbers as the C++ SPIRE (bit-for-bit where that is achievable; the
  tiers below define it).
* **`continuous`**: uses the signed-distance / implicit-solid method of the MISTER PLIS *SPIRE 3D model*
  tool (`michalby/tools-png`: `_spire.py`, `spire_model.py`).

The plan describes the work only. No code is written yet.

---

## 0. Definitions: what "100 % replication" means

| Tier | Applies to | Requirement |
|---|---|---|
| **T1 bit-exact** | `exact` engine: voxel positions (`points`, float32), `grid`, `channel`, squared distance map, `projection` (float32), 8-bit image bytes, PNG pixel data, parameter files, batch summary files, voxel-face surface areas, volumes | Identical arrays and bytes on the same platform (x86-64, glibc libm) as a reference C++ build |
| **T2 numeric** | CGAL surface areas, legend-rendered PNGs (font rasterisation) | Within stated tolerances, e.g. area ±0.5 %, threshold ±1 voxel |
| **T3 behavioural** | GUI, threading, dialogs, post-processing noise (time-seeded in C++, so not reproducible even there) | Same controls, ranges, defaults, order of operations and outputs |
| **C** | `continuous` engine | Same parameters, orientation and pixel grid as `exact`. Images agree with `exact` to correlation > 0.9 at default settings. (`tools-png` already runs this check, at non-default test parameters, against `fixtures/spire_gyroid_211.png`, an image from the C++ batch tool.) |

Every feature in the C++ code gets a row in the feature matrix (§11) with its tier.

---

## 1. What is being ported (source inventory)

| C++ file(s) | Lines | Role | Goes to |
|---|---|---|---|
| `surface_projection.{hpp,cpp}` | 2 700 | Core: geometry, voxelisation, channels, projection, measurements, parameter I/O | `spire.core.*`, `spire.engines.exact` |
| `level_sets.{hpp,cpp}` | 200 | 7 (+1 unused) level-set formulas; three are long Fourier series | `spire.core.level_sets` (+ generated coefficient tables) |
| `surface_areas_tables.hpp` | 190 | Level ↔ volume-proportion lookup tables (G, D, P, I-WF, Lonsdaleite; identity for rods) | `spire.core.tables` (generated) |
| `vec_mat_math.hpp`, `auxiliary.hpp` | 470 | 3×3 maths, rotations, Rodrigues, string helpers | `spire.core.linalg` (tiny; plain floats, no NumPy, for exact operation order) |
| `ext_libs/iml-1.0.5` (`kernelLong`) | — | Integer kernel of `(h k l)` → in-plane lattice vectors, **without** LLL (`reduce = 0`) | `spire.core.lattice.kernel_long` (pure Python port of the 1×3 case) |
| `distance_transform.{hpp,cpp}` | 860 | Felzenszwalb–Huttenlocher separable squared EDT, float32 storage with double intermediates (periodic and non-periodic, anisotropic), max-radius-covering transform | **Rust** `spire_kernels::edt` |
| `homotopic_thinning.{hpp,cpp}` | 475 | Priority-queue homotopic thinning; non-standard simple-point test (6/26 components, background also in N26, signed-value equality) — port literally, not via a standard lookup table | **Rust** `spire_kernels::thinning` |
| `percolation_analysis.{hpp,cpp}` | 745 | Hoshen–Kopelman clusters, percolation threshold by dilation sweep | **Rust** `spire_kernels::percolation` |
| `iterable_voxel.{hpp,cpp}` | 556 | Periodic neighbour navigation, z-fastest layout | Rust (internal) + NumPy helper for Python references |
| `img_manip.{hpp,cpp}`, `img_out.{hpp,cpp}` | 700 | Blur, noise, grains, image mixing, PNG/PGM I/O | `spire.imaging` (NumPy; hot convolution optionally in Rust) |
| `svglib.hpp`, `drawme.{hpp,cpp}`, `slice_orientation_visualisation.*` | 890 | SVG orientation sketch | `spire.gui.orientation_svg` (string builder, same output) |
| `batch_lib.{hpp,cpp}`, `batch_tool.cpp` | 1 000 | Parameter sweeps, random mode, summary files, CLI | `spire.batch`, `spire.cli.batch` |
| `qt_gui.*`, `qt_sp.*`, `qt_main.cpp`, `sp_gui_tooltips.h` | 3 900 | Qt5 GUI, four worker threads, legend rendering | `spire.gui` (PySide6) |
| `global_settings.hpp`, `global_settings.conf` (repo root) | 170 | Config parser and keys | `spire.config` |
| `get_channel_proportions.cpp` | 170 | Generator for the lookup tables | `spire.cli.channel_proportions` |
| `lookuptable_builder.cpp`, `minimal_terminal.cpp` | 220 | Dead code (not in CMake / stub) | Not ported. The OFF-mesh export idea is covered by the continuous engine's mesh export. |
| CGAL advancing-front reconstruction | — | Membrane surface area | `spire.measure.area_cgal` (optional dependency, see §6.4) |

---

## 2. Target architecture

```
python/spire/
  __init__.py            Public API: Params, project(), measure(), Engine enum
  params.py              Params dataclass + validating setters that mirror the C++ setters
                         (same clamps, same exception messages), set_parameter/get_parameter by
                         name, the 13 parameter_names / _hr / _short tables
  config.py              global_settings.conf parser (same quirks: strip, '=' split, -1 = "GUI resolution")
  core/
    linalg.py            Port of VEC_MAT_MATH (pure float, same evaluation order)
    lattice.py           update_a (A_dir, A_rec), kernel_long, compute_smallest_uc,
                         compute_periodicity, mod(), set_orientation_from_hkl, slice frame,
                         set_slice_to_uc, set_slice_to_primitive_uc
    level_sets.py        7 surfaces: value (and gradient, for the continuous engine)
    _fourier_tables.py   GENERATED from level_sets.cpp: (coef, kx, ky, kz, trig-pattern) terms in source order
    tables.py            GENERATED from surface_areas_tables.hpp, with std::map duplicate-key semantics
    geometry.py          SliceGeometry: L, dx/dy/dz, n_points_{x,y,z}, voxel centre generator
    image.py             get_image (LIN/LOG, truncating cast, invert), PNG write (8-bit grey)
    paramfile.py         write_parameters / read_parameters (byte-compatible format)
  engines/
    base.py              Engine protocol: run(params) -> ProjectionResult
    exact/               §4
    continuous/          §5 (absorbs tools-png/_spire.py)
  measure/               volumes, areas, percolation, networks, max pore radius (engine-agnostic API)
  imaging.py             post-processing: blur, noise, grains, add_images, invert
  batch.py               batch_creation: list/range parsing, odometer, hkl de-duplication, random mode
  gui/                   PySide6 app (§7)
  cli/                   spire (project | batch | measure | export | tables), SPIRE_batch_tool-compatible entry point
rust/spire-kernels/      PyO3 + maturin crate (§6)
tests/
  parity/                golden data from the C++ build + comparison tests
  unit/, property/, gui/ (pytest-qt)
tools/golden/            C++ harness that dumps internal arrays (test-only, links the original sources)
```

**Data model.** One `Params` object holds everything that `surface_projection` stores as parameters:
`type, uc_scale_ab, uc_scale_c, surface_level, L[3], slice_position, h, k, l, n_points_x, n_points_z,
membranes[(dist, width)…], channel_filled[…]`. Derived state (`a, inv_a, A_dir, A_rec, theta, phi, b1, b2,
alpha, uc_dim_in_orientation, n_points_y, dx, dy, dz`) is recomputed by one function `derive(params)`. That
function mirrors `update_geometry()` and its call order exactly, because some quirks depend on it:
`n_points_y = int(n_points_x * (L[1]/L[0]))` (this grouping; `val <= 0` → `n_points_y = 1` and throw) is
recomputed on every geometry update, then `dx, dy, dz = L/n_points`. The `set_n_points_z_to_unitcell` bug
(writes `dy` instead of `dz`) is **not** part of `update_geometry`; it lives in that setter, which the GUI
measurement set-up and the table generator call. The next `update_geometry` recomputes `dy`/`dz`, so it only
matters if something reads `dy` in between. The setter is ported as-is in `params.py`.

**Engine interface.**

```text
ProjectionResult
  projection: float32[ny, nx]      (both engines)
  grid:       int16[ny, nx, nz]    (exact; continuous: optional, its solid sampled on the same nodes)
  channel:    int16[ny, nx, nz]    (signed channel ids, same convention)
  dist2:      float32[...]         (exact: squared EDT; continuous: squared signed distance)
  points:     float32[..., 3]      (lazy; only for export)
  mesh:       optional (continuous)
```

The array layout matches C++: index `z + x·nz + y·nz·nx`, so `reshape(ny, nx, nz)` is a free view.
This keeps export files and the Rust kernels layout-compatible.

---

## 3. Shared core (used by both engines)

These pieces decide *what* is projected and *how it is oriented*. Both engines must share them so their
images line up pixel for pixel.

### 3.1 Lattice and orientation (T1)

1. **`update_a`**: `a = uc_scale · unitcell_dim[type]` (Lonsdaleite `{1, √3, 1.732692}`),
   `inv_a = 2π/a`, `A_dir = diag(a)`, `A_rec` from cross products **multiplied by**
   `scale = 1.0/triple_product` (not divided by the triple product: the rounding differs).
2. **`kernel_long(h, k, l)`**: port the 1×3 path of IML `nullspace.c::kernelLong(1, 3, A, &K, 0)`.
   `tools-png/_spire.py::spire_kernel` is already a closed-form version. Its committed test checks it against
   9 IML results (`tests/test_tools.py`); the docstring also claims a check for every hkl in −6…6, but no such
   test exists, and the tool itself does not bound hkl. The GUI allows −500…500, so:
   * write a direct port of the IML code path (echelon form → kernel basis, no LLL) as the reference;
   * keep the closed form as the fast path;
   * build IML from `ext_libs/` with `cffi` in the test environment and compare all three for
     **every** hkl in −30…30³ plus 10 000 random triples up to ±500.
3. **`compute_smallest_uc`**: lengths through `A_dir`; `alpha = acos(...)`; the longer vector is `b1`,
   and on a tie `b1 = y`. **`compute_periodicity`** walks along the normal in steps of the lattice-plane
   distance with the C++ `mod()` (tolerance 1e-5, "snap to integer" rule) up to cutoff 2000. Port it
   literally, including `max_steps = int(cutoff/d) + 1`.
4. **`set_orientation_from_hkl`**: φ from `acos` with the `n[1] < 0 → 2π − φ` fix; θ = `acos(n·z)`.
5. **Slice frame** (`set_up_points`): Ry(θ), then Rz(φ), then the in-plane Rodrigues rotation that puts x on
   `b1`. The "guess the direction, else rotate by −2·ang" step uses the exact `1e-15` tests, and the quotient
   is clamped only when `|1 − q| < 1e-15`. Port with plain Python floats in the same order.
   `tools-png::spire_frame` already does this for cubic cells. Generalise it to non-cubic `A_rec` / `A_dir`
   for Lonsdaleite.
6. **Voxel positions (exact engine)**: loops y → x → z with **accumulated** coordinates
   (`jx += dx`, `iy += dy`, `kz += dz`, starting at `-L/2` and `slice_position − L[2]/2`). The positions
   are computed in double and **stored as float32**, and the level set is evaluated on the float32 values.
   The vectorised version must build the same accumulated sequences: `np.cumsum` does *not* give the same
   rounding as repeated `+=`, so generate the three 1-D axes with an explicit sequential loop (they are
   short) and then broadcast. The multiply-adds `jx*nx[0] + iy*ny[0] + kz*nz[0]` must be done in double
   **without FMA contraction**. NumPy does not contract; the C++ reference must be built without
   `-march=native` / `-ffp-contract=fast`, and the default CMake Release flags are fine on x86-64.
   On aarch64 GCC contracts by default, so golden files are produced on x86-64 only.

### 3.2 Level sets (T1)

* Gyroid, Diamond, Primitive and I-WF are short closed forms. Port them with the same operand order.
* Lonsdaleite (7 terms incl. the constant), β-M (124 terms) and Σ⁺ (122 terms) are long Fourier sums.
  **Generate** `_fourier_tables.py` from `level_sets.cpp` with a small parser (a regex over the
  `±coef*trig(n*freq*x)*…` products). Keep the **source term order**, because double addition is not
  associative. Evaluate them as an explicit left-to-right sum over terms (NumPy loop over ~130 terms
  on whole arrays: fast enough).
* **libm parity.** `sin`/`cos` must give the same results as glibc's. NumPy's float64 `sin`/`cos` may use
  its own SIMD kernels (SVML / Highway) on some CPUs, which differ from glibc by up to 1 ulp. Values that land
  exactly on the `surface_level ± level_min_width` window would then flip. Mitigation, in order of preference:
  1. evaluate the exact engine's level sets in the Rust kernel (`f64::sin` → system libm, the same glibc
     the C++ build uses);
  2. or run NumPy with `NPY_DISABLE_CPU_FEATURES` for the affected dispatch targets in parity tests;
  3. document that bit-exactness is guaranteed only with (1).
* **Gradients** (continuous engine only): analytic, generated from the same term tables (d/dx of each
  product term), extending `tools-png::level_set_grad` beyond G/D/P.
* `lonsdaleite_topo` is ported but not exposed, as in C++.

### 3.3 Volume-proportion tables (T1)

Generate `tables.py` from `surface_areas_tables.hpp`. Rebuild each `std::map` with **first-insert-wins**
de-duplication (initializer-list semantics), then sort. `get_level` / `get_prop` use `upper_bound`
semantics with end clamping. Rods (`Beta-M`, `Sigma-P`) fall back to `GENERAL_INV` (identity on
−1…1) with a warning, as in C++. `tools-png` stores only the forward (`*_SURFACE_VOL`) tables for G/D/P,
already de-duplicated first-insert-wins, so its `level_from_volume` matches `get_level` (up to
`np.interp` vs `upper_bound` at exact knots). Its `volume_from_level` reverses the forward table instead of
using `*_SURFACE_VOL_INV`, so it lacks the INV plateau points (e.g. G `{-3.4…-1.6, 1}`, P `{3.2, 0}`) and
differs from C++ `get_prop` there. The shared module (both tables, all surfaces) replaces it.

### 3.4 Image output (T1)

`get_image(invert, scaling)`:
* min/max over float32;
* LIN: `(p − min)/(max − min)·255` in float32, then a **truncating** cast to uint8;
* LOG: `log(p + 1)` applied to min/max and to the pixels;
* invert: `255 − u`.

Undefined behaviour on a constant image (`max == min` → NaN → cast) is pinned to the observed x86-64
result: NaN → 0 under `cvttss2si` semantics on GCC, verified by a golden test. PNG: 8-bit grey, no
interlace. Pixel data is compared after decoding, not as compressed bytes, because zlib versions differ.
Also provide the ASCII PGM (P2) writer from `img_out.cpp`.

### 3.5 Parameter files and config (T1)

* `write_parameters`: same keys, order and number formatting. `std::ostream` default precision is 6
  significant digits in `%g` style, so use Python `format(x, '.6g')` with the C++ special cases
  checked by tests.
* `read_parameters`: accept the same input, including the `<membranes>` block and the comment/space rules.
  It then calls `update_geometry` and `compute_projection`, as C++ does.
* `global_settings.conf`: same keys and semantics. The C++ batch tool (`batch_tool.cpp:409`) and the table
  generator (`get_channel_proportions.cpp:33`) open the misspelled `global_settins.conf`, so they always use
  the built-in defaults; only the GUI (`qt_main.cpp`) reads the real file. The only setting these tools use
  is `level_min_width`, whose default (0.05) equals the shipped value, so the typo has no visible effect with
  the shipped config; it matters only if a user edits `level_min_width`. The port reproduces this only behind
  `--compat-config-typo`; by default it reads the real file and says so in the docs.

---

## 4. Engine A: `exact` (port of `surface_projection::compute_projection`)

Pipeline, one function per C++ step, same order:

1. `update_containers`: resize `grid`, `channel` (int16) and `projection` (float32); only `projection` is
   zeroed here. `grid` is zeroed in `compute_projection` after `set_up_points`; `channel` is never zeroed
   (`set_grid` overwrites every element). Output is the same as allocating all three zeroed.
2. `set_up_points`: §3.1.6.
3. `set_grid`:
   1. `level = f(points)`. Set `grid = 1` where `c − w < level ≤ c + w` (`w = level_min_width`,
      default 0.05). Set `channel = −1` where `level > c`, else `+1`.
   2. **EDT #1** (non-periodic) on `grid`. This must be the **Felzenszwalb–Huttenlocher port with float32
      storage**; the intersection `s` and the envelope evaluation are computed in double (`pixsize` is a
      double) and rounded to float on store, so a pure-f32 kernel is not bit-faithful. Quirks:
      * the background cost is `max = max(n)·max(px)·10`. That value is **not squared and not ∞**, so
        squared distances saturate there, which can change channel assignment for far membranes;
      * the three passes in the order z → y → x with repacking;
      * the intersection formula as written;
      * initial envelope bounds `±float(p)·FLT_MAX`, evaluated in float, so they are ±inf for p > 1; every
        bound added later is plain `FLT_MAX`;
      * periodic mode's `int(0.5N)` versus `round(0.5N)` asymmetry for odd N.
      SciPy's `distance_transform_edt` is **not** acceptable here: it is exact, but it lacks the sentinel
      saturation and uses float64.
   3. Membrane boundaries `mem_pos = sorted([d ± w/2] + [−DBL_MAX, +DBL_MAX])`, a sorted **list that keeps
      duplicates** (touching membranes give empty intervals that still consume an id). Then
      `channel = sign · (id+1)`, where `id` is the first interval with
      `mem_pos[id] ≤ sign·sqrt(d²) < mem_pos[id+1]`. `sqrt` is taken in double on a float input.
   4. Secondary marking: main membrane `sqrt(d²) < 0.5·w0`. For each further membrane, distance in
      `(|d| − w/2, |d| + w/2)` (open interval) on the matching side. **Keep the C++ side convention:**
      `d ≥ 0` membranes go with `channel > 0`, i.e. the `f ≤ c` side.
   5. **EDT #2** on the updated grid. Nothing downstream reads it: percolation and networks run their own
      EDT on `dt` and overwrite it, volumes and areas use none. Port it for the `dist2` dump/export only.
4. Channel colouring: loop over `channel_filled`. Even index: if the flag ≠ 0, set the channel to 1.
   Odd index: if the flag ≠ 1, set it to 0. Same order (`set_channel_color` also rewrites
   `channel_filled[id−1]`).
5. `project_grid`: `projection[y, x] = count(grid[y, x, :] == 1)` as float32. Integer counts are exact.

Vectorisation: steps 1, 3.1, 3.3, 3.4, 4 and 5 are NumPy one-liners on `(ny, nx, nz)` arrays. The two
EDTs are Rust. Memory at 600 × 600 × 250 is 90 M voxels, about 1.3 GB of arrays at 15 bytes per voxel.
Use int8 internally where C++ uses short but values fit, and convert at the API boundary. Offer
`points` lazily, because it alone would be 1 GB as float32 at that size.

### 4.1 Measurements in the exact engine (port of the `sp_stats` flow)

`update_measurements(what)` = `update_geometry` → `compute_projection` → `merge_adjacent_channels` →
dispatch on `what`:

| Measurement | C++ | Port | Tier |
|---|---|---|---|
| Volumes | `volumes[abs(channel)−1] += dx·dy·dz` per voxel (repeated addition, not count × volume) | NumPy `bincount` (summation order: accumulate in index order to be bit-exact, `math.fsum` is *not* the same; use a Rust or `np.add.reduce` sequential loop) | T1 |
| Areas (no CGAL) | face counting against 6 periodic neighbours for even channels | NumPy `roll` comparisons, sequential sum of the face areas in voxel order | T1 |
| Areas (CGAL) | AFSR on surface points + mt19937 jitter: the generator is re-created (default seed 5489) for every membrane; three `normal_distribution` objects (σ = 1e-4·dx/dy/dz), each with its own Marsaglia cached value, draw x, y, z interleaved per point from one generator | §6.4 | T2 |
| Percolation | EDT (periodic or not; the flag only reaches the EDT, cluster labelling is always non-periodic) → `percolation_analysis` for odd (non-membrane) channel ids `2i+1`; filled channel → 0; returns `2·threshold` (a diameter); max pore radius = max sqrt(d²) in channel. Distances are de-duplicated in an ordered `std::set`, so there is no implementation-defined tie order. `threshold` is uninitialised if nothing percolates or no voxel has d² > 0 | Rust | T1 |
| Networks | EDT (periodic) → homotopic thinning of channels 1 and `membranes.size()+1`; `get_minimal_channel_diameter` returns the minimum sqrt(d²) on the skeleton, i.e. a **radius** despite its name (no ×2) | Rust | T2 (tie order of `std::multimap` × `unordered_set` iteration is implementation-defined) |
| Max-radius-covering, width distribution, surface points (6/18/26) | | Rust / NumPy | T1 |

The UC-versus-slice option (`set_slice_to_primitive_uc` → hkl 001, `L = a`, position 0) and the
`res_measure_*` overrides go in `measure/__init__.py`, exactly as the GUI does them.

### 4.2 Upstream bugs and how the exact engine treats them

| Upstream behaviour | Exact engine | Continuous engine / GUI |
|---|---|---|
| EDT sentinel saturates large distances | replicate | n/a (true distances) |
| `set_n_points_z_to_unitcell` writes `dy` | replicate | — |
| `set_n_points_z(≤0)` sets 50 and throws; `set_n_points_z_to_unitcell` error path sets `n_points_y = 50` | replicate | — |
| `get_parameter` has no final `return`: `"membrane_width"` without a membrane at 0, and any unrecognised name → UB | return NaN / raise, and warn | — |
| batch range with negative step never terminates | raise an error instead (replicating a hang is pointless) | — |
| `set_random_parameters`: misplaced bracket `int(v == 1)`, so `int(v) == 0` (any v in (−1, 1)) → uniform, exactly 1.0 → normal, anything else → uninitialised | replicate the uniform/normal mapping, raise otherwise | — |
| `get_percolation_threshold` returns an uninitialised value if never percolating, or if no voxel has d² > 0 | warn; return the previous channel's threshold (what the stale stack slot holds in the reference build, matched on all golden cases), 0 for the first channel (golden case_099: C++ returns 3.3e19) | — |
| Constant image → NaN cast | pin to the observed value | — |
| GUI "UC scale z" never enabled (no "Wurtzite" surface) | replicate by default; an option enables it for Lonsdaleite | same |
| `--filled_channels` length check counts numbers, not pairs | replicate in the `SPIRE_batch_tool` compatibility CLI, document | fixed in the new `spire batch` CLI |

---

## 5. Engine B: `continuous` (the MISTER PLIS method)

Source: `tools-png/_spire.py` (≈570 lines, already NumPy/SciPy/scikit-image/trimesh). It already contains
a port of SPIRE's orientation, the volume tables for G/D/P, parameter-file parsing, and:

1. **Surface seeds:** sample `f − c` on a grid padded by `reach`, then take the marching-cubes vertices of
   `f = c`.
2. **Signed distance, capped at `reach`** at every node: k-d tree (`cKDTree`, `distance_upper_bound = reach`)
   to the nearest vertex (nodes with no vertex within `reach` get `reach`); the result is the minimum of that
   vertex distance and `_refine`: 3 rounds of {2 Newton projections onto `f = c`, tangent-plane step
   towards the query point}, then 2 final Newton steps. Sign `+` where `f ≤ c`, as in SPIRE.
3. **Implicit solid:** the filled `[lo, hi]` intervals of signed distance, built from membranes and
   `filled` and merged where they touch, combined as `φ = min_i max(lo_i − s, s − hi_i)`. Intersect with
   the slice box.
4. **Projection:** `(φ < 0).sum(axis=z)`. **Mesh:** marching cubes on the boxed field → trimesh clean-up,
   loose-piece removal, Taubin smoothing with box-face vertices constrained to slide within their face, guarded quadric decimation, axis flip so
   that +Z top view = SPIRE image.

Work needed to turn this into a full SPIRE engine:

| # | Task | Notes |
|---|---|---|
| B1 | Move `_spire.py` into `spire.engines.continuous`, splitting off what `spire.core` already provides (orientation, tables, level sets, param-file parsing) | `tools-png` keeps its copy for now. Its boundary test (`tests/test_boundary.py`) only rejects `mister_plis.*` modules other than `mister_plis.toolkit` and absolute `tools.*` imports; a third-party `spire` import would pass. Later it can vendor or depend on `spire`. |
| B2 | All 7 surfaces | Value and gradient from the generated term tables (§3.2). The Newton/foot-point code is surface-agnostic once `f` and `∇f` are pluggable. |
| B3 | Non-cubic cells (Lonsdaleite) | `spire_frame` currently assumes `A_rec · hkl ∝ hkl`. Use the shared general frame (§3.1.5); `level_set(…, a)` takes a 3-vector. |
| B4 | **Same pixel grid as `exact`** | `tools-png`'s `build_mesh` samples cell centres `−L/2 + (j + ½)h`. SPIRE samples `−L/2 + j·dx` with `n_points_x` given and `n_points_y = int(n_x·(Ly/Lx))`. Make the grid a parameter: `grid="spire"` (default in the app: same `n_points`, same node positions, so the two engines can be diffed pixel by pixel) or `grid="centered"` (the `tools-png` `build_mesh` behaviour: `n = max(2, ceil(L/voxel))`, spacing `h = L/n`; `build_surface` instead puts nodes on the box faces, `linspace(−L/2, L/2, n+1)`). |
| B5 | Projection modes | (a) `count`: number of solid nodes per column, like SPIRE; (b) `supersample=k`: k sub-nodes per voxel along z (and optionally in-plane) for an anti-aliased image; (c) `ray`: the exact path length through the solid per pixel ray, from 1-D root finding of `s(t) = lo_i, hi_i` along the column using the smooth distance field. (c) is the "true" projection and does not depend on `n_z`. Image scaling still goes through §3.4 so LIN/LOG/invert behave identically. |
| B6 | Channel labels for measurements | `channel = sign · (interval index + 1)` from the signed distance and `mem_pos`, the same convention as the exact engine. Then every measurement in §4.1 runs unchanged on continuous output. |
| B7 | Continuous measurements (better than voxel counting) | Volumes: integrate the solid fraction from the distance field (with sub-voxel coverage `clip(½ − s/h, 0, 1)`). Areas: area of the marching-cubes mesh of each membrane's faces, clipped to the box. **This replaces CGAL entirely.** Percolation: the same percolation algorithm on the continuous distance field sampled on the grid (a true distance to the *surface*, not to a voxelised shell). Max pore radius: max of `s` in the channel. |
| B8 | Performance | The k-d tree + refinement is O(N log M) and vectorised. Default view (150 × 150 × 75 ≈ 1.7 M nodes) is ~1–3 s in NumPy. The Rust kernel adds `refine_foot_points` (rayon) if profiling shows the Newton loop dominating. Autoupdate in the GUI uses a coarse preview grid first. |
| B9 | Mesh / 3D export | `build_mesh`, `build_surface` (sheet at offset), `finish_mesh`, `finish_surface` move over unchanged from `_spire.py`. STL/OBJ/PLY/GLB export (`FORMATS`) and the plotly preview live in `spire_model.py` (which depends on `mister_plis.toolkit`) and are re-implemented. Exposed in the GUI Export tab and the CLI (`spire mesh …`). |

**Expected differences from `exact`, by design (documented in the user guide):**

* `exact` builds the main membrane as a voxel shell `|f − c| < 0.05` (a level-set width, not a length)
  and then grows it with a voxel EDT. Its effective width is about `w + shell thickness` and depends on
  resolution and position in the unit cell. `continuous` uses the true width `w` everywhere.
* `exact` distances are measured to the voxelised shell and are quantised and saturated (§4). `continuous`
  distances are true distances to the analytic surface.
* Hence `continuous` images are slightly thinner and smoother at low resolution, and the two converge as
  resolution grows. The parity suite tracks this (§9.4).

---

## 6. Performance plan: what is Python and what is Rust

### 6.1 Budget

The GUI default is `sp`: x = 150, z = 75 (y follows the aspect ratio, ~150 for a square slice), about
1.7 M voxels. The maximum is 600 × 600 × 250 = 90 M voxels. Measurements copy the GUI resolution; the shipped
config overrides only percolation (`res_measure_perc = 76`; vol/area are −1), and the network measurement
hard-codes x = 76. y and z follow the unit cell, so 76³ = 0.44 M voxels in the cubic primitive-cell case.
Target: a default projection in **< 0.5 s** (`exact`) and < 3 s (`continuous`), and a 76³ percolation
measurement in < 2 s.

| Step | Pure Python | NumPy | Rust (rayon) | Decision |
|---|---|---|---|---|
| Level-set eval, 1.7 M pts (G) | ~3 s | 0.05 s | 0.02 s | NumPy for continuous; Rust for exact (libm parity, §3.2) |
| Level-set eval, β-M (130 terms) | minutes | ~2 s | ~0.4 s | Rust for both, with a NumPy fallback |
| FH EDT 3D float32 | ~60 s | not vectorisable as written | ~0.05 s | **Rust** |
| Channel assignment, marking, projection | ~10 s | 0.05 s | — | NumPy |
| Percolation (re-cluster for every distinct distance value: O(#d · N)) | hours | — | seconds | **Rust**: same algorithm for parity, plus an optional fast mode (union-find with a sorted-distance sweep, O(N α(N)); equal only if it keeps non-periodic labelling and the "one cluster percolates in x, y and z at once" criterion) |
| Homotopic thinning (BFS per point) | hours | — | seconds | **Rust** |
| Voxel-face area, volumes, surface points | ~10 s | 0.02 s | — | NumPy |
| Gaussian blur (full 2-D 6σ+1 kernel, periodic) | slow | `scipy.ndimage.convolve(mode='wrap')` ≈ exact in float64 | — | NumPy/SciPy, then the truncating cast; verify bit equality |
| k-d tree + Newton (continuous) | — | 1–3 s | optional | NumPy/SciPy |

**Conclusion:** Python is the main language. Rust is a small, well-bounded extension of about
1 500 lines: EDT, max-radius covering, Hoshen–Kopelman percolation, homotopic thinning, and the exact
level-set / voxel-position kernel. Everything else stays in Python. A full Rust rewrite is not
justified: the GUI, batch logic, I/O and meshing are not hot paths.

### 6.2 Rust crate `spire-kernels`

* PyO3 + maturin, with `numpy` crate (`PyReadonlyArray3`, zero-copy). abi3 wheels for CPython 3.10+
  on Linux, macOS and Windows, built in CI with `maturin-action`.
* Modules:
  * `edt` (`edt_sq_f32(grid, dims, spacing, periodic) -> f32[]`, bit-faithful);
  * `mrct`;
  * `percolation` (`threshold(channel, dist2, dims, ch_id)` — labelling is non-periodic as in C++; periodicity enters only via the EDT — plus `clusters`);
  * `thinning` (`skeleton(channel, dist2, dims, ch_id)`);
  * `voxels` (`points_and_levels(params…) -> (f32 points?, f64 levels)` with the accumulated loops);
  * `neighbours` (6/18/26 in C++ order).
* **No `-ffast-math` equivalents**, and no FMA contraction (Rust never contracts implicitly).
* Each Rust function has a **pure-Python reference** in `spire/_reference/` that is slow but readable.
  Property tests compare the two on random small grids, and parity tests compare both with C++.
* Fallback: if the wheel is missing, the package still imports and uses the references with a
  performance warning, so a broken toolchain never blocks the GUI.

### 6.3 Determinism in thinning and percolation

The C++ thinning pops a `std::multimap<float, int>` keyed by `sqrt(d²)`. Equal keys pop in insertion order.
The initial seeding iterates an `std::unordered_set<int>` (libstdc++-specific order); points re-queued after
a deletion come from the deterministic 26-neighbour vector; the skeleton is again an `unordered_set`, and
its iteration order is the line order of the exported network files.

**Done in M4 (option 1, emulation):** `usetemu.rs` / `_reference/unordered_set.py` model libstdc++'s
node list (`_M_insert_bucket_begin`, `_M_rehash_aux`) and `_Prime_rehash_policy` (bucket counts 1, 13,
29, 59, 127, …; a set grows when an insertion meets size = bucket count).
`tools/codegen/unordered_set_probe.cpp` prints the real counts and iteration orders, and a test compares
the model with them. With it, skeletons, their order, `get_minimal_channel_diameter` and every `print_*`
export are bit-identical on all golden network cases. Grids narrower than 3 voxels are rejected (the C++
loops past the end of a vector there). T1 holds for the libstdc++ reference build; MSVC/libc++ builds of
SPIRE would order differently.

### 6.4 Surface area with CGAL

* `exact` + `--area=voxel` (the C++ build without CGAL): T1.
* `exact` + `--area=cgal`: use the `cgal` Python bindings (`cgal-swig-bindings`, which ship
  `Advancing_front_surface_reconstruction`) if the custom `Perimeter` priority can be passed. If not, add a
  ~150-line C++ shim compiled with the optional extra `spire[cgal]`. The jitter reproduces
  `std::mt19937` (default seed 5489: NumPy `RandomState(5489)` has the same state) plus a libstdc++
  `normal_distribution` port (`generate_canonical<double, 53>` from two 32-bit draws, Marsaglia polar with
  cached second value). T2 tolerance, because AFSR is sensitive to tiny ordering differences.
* `continuous`: mesh area (§5 B7). This is the recommended default and has no CGAL dependency.
* **Done (M8):** a C++ shim (`rust/spire-kernels/cgal/afsr.cpp`, cargo feature `cgal`) with the jitter
  vectorised in Python (NumPy's legacy `RandomState(5489)` gives the same stream). The facets are summed in
  a canonical order, because CGAL's order depends on heap addresses. Ties can also change the triangulation:
  Σ⁺ rods in the golden cases take one of three, up to 4e-3 apart. The C++ hides this only because every
  fresh process has the same heap layout.

---

## 7. GUI (PySide6, Qt 6)

A one-to-one rebuild of `qt_gui.cpp` / `qt_sp.cpp`, using `QtWidgets` + `QtSvgWidgets`.

* **Tabs:** Parameters, Measurements, Batch creation, Post Processing, Export, About, License, with the
  same widgets, ranges, steps, decimals, defaults and tooltips (`sp_gui_tooltips.h` → `tooltips.py`).
  Replicated quirks:
  * the initial value-spinbox range is 0–99.99 until the control combo changes;
  * the UC-z spinbox maximum is 99.99;
  * membrane row 0: if `d ≠ 0` or `w < 0.02`, both are reset to `d = 0, w = 0.02` with the same message
    (a valid width of 0.02 or more at `d = 0` is kept; an earlier draft of this plan said otherwise);
  * "Fill in projection" checkboxes are labelled `Channel i` / `Membrane i`;
  * X resolution 1–600, Z resolution 1–250;
  * Invert is checked by default.
* **New controls:** an engine selector (`exact` / `continuous`), the continuous projection mode (count /
  supersample / ray), and in Export: "Save 3D model…" (STL/OBJ/PLY/GLB, Taubin, decimation, etc., from
  `spire_model.py`'s inputs).
* **Threading:** C++ uses four `QThread`s and touches `sp` from several of them without locks. The port
  uses one serial `QThread` worker per role (projection, measurement, batch, export; `gui.workers`) and immutable
  `Params` snapshots. That fixes the races without changing what the user sees. The status-bar
  Ready/Busy indicators, "request compute only when idle" and autoupdate semantics stay the same.
  A cancellation token plus progress callbacks (as in MISTER PLIS's `progress(fraction, msg)`) lets long
  jobs be stopped.
* **Display path (`update_view`):** `get_image(False, scaling)` → blur → grains (create, blur, mix with
  `add_images`) → noise → invert → unit-cell overlay (`draw_unitcell`: integer-truncated pixel lengths,
  pen width `int(w/100)`, colours from config). Keep this order. The batch CLI uses a different order
  (§8), and both are kept.
* **Orientation sketch:** a byte-identical port of `svglib` + `drawme` + `slice_orientation_visualisation`.
  It is a string builder; test it by comparing SVG strings with C++ output.
* **Legend rendering (`save_png_legend`):** replicate the layout maths (font pixel size `int(0.045·h)`,
  minimum 25 → scale, columns = `max(1, w/max_word_width)`, rows, `1.2·pixsize` row height,
  nearest-neighbour `scaledToHeight`). Use Qt's `QPainter` with the default font and `AllLowercase`.
  T2 because fonts differ by platform.
* **Status bar:** the same six permanent fields (uc, orientation, pixel size, uc-orientation legend, measurement status, projection status) and the HTML-coloured base-vector legend.

---

## 8. Batch and command-line tools

* `spire.batch.BatchCreation`:
  * `add_parameter(name, "1,2,3" | "start:stop:step")` with accumulated-double range generation (so
    endpoint inclusion matches);
  * an odometer where the last parameter changes fastest;
  * hkl de-duplication by gcd-reduced signed triple, with the reset rules;
  * `set_parameter` exceptions skip a combination; the counter still increments;
  * random mode (`mt19937(seed)`, uniform or normal per parameter, `--skip` strides, `--quadratic`).
    For bit parity with C++ random batches, ports of `uniform_real_distribution` and the libstdc++ normal
    distribution (shared with §6.4).
* **GUI batch callback:** `<prefix>_<n>.png` (not padded) and a summary `fn␣␣␣␣name=value …` over all 13
  names. With "render parameters", only swept parameters, or all of them with "render all".
* **`SPIRE_batch_tool` compatible CLI** (`spire-batch-compat`):
  * same argument detection (a parameter name at char 1 or 2);
  * `--membranes`, `--filled_channels`, `--resolution x,z`, `--fn_prefix`, `--summary_format human|csv`,
    `--mode ordered|random`, `--N`, `--quadratic`, `--gaussian_noise`, `--gaussian_blur`, `--add_grains`
    (7 values), `--skip`, `--post_processing files…`;
  * `<prefix>_%05d.png`;
  * invert **before** post-processing, then grains → blur → noise;
  * `<prefix>_faulty.txt` in random mode;
  * csv/human summaries.
* **New CLI** (`spire …`): `project`, `batch` (same semantics, sane validation, `--engine`, `--jobs N`
  for process-parallel batches), `measure`, `export grid|surface-points|network|width-dist|mrct`, `mesh`,
  `tables` (the `get_channel_proportions` generator: res 200, levels −3.5…3.52 in steps of 0.1, output
  `vols_<name>.dat` with both table blocks; it can regenerate all surfaces, not just Lonsdaleite).
* **Post-processing** (`spire.imaging`): `gaussian_blur` (σ = kernel size, 6σ+1 kernel, periodic,
  truncating), `gaussian_noise` (N(0, 1/6)·mag, short-truncation, min/max rescale **from 0**), `add_grains`
  / `create_grains` (inclusive `uniform_int(0, w)`, disc fill with wrap, short accumulation, rescale from
  0), `add_images` (ushort truncation, min 255 / max 0 initial). Seeds: the C++ uses system-clock seeds,
  so the default is "random". An optional `seed=` makes runs reproducible, which C++ cannot do.

---

## 9. Testing and parity strategy

### 9.1 Reference build

Docker image `spire-ref` (Ubuntu LTS, GCC, Qt5, libpng, GMP, OpenBLAS, CGAL), built from this fork's
unchanged `src/` with Release flags. Two variants: with and without CGAL.

### 9.2 Golden harness (`tools/golden/dump.cpp`, test-only)

A small C++ program that links the original sources and, for a JSON list of parameter sets, writes raw
little-endian dumps:
* `points.f32`, `grid.i16`, `channel.i16`, `dist2.f32` (after EDT #1 and #2), `projection.f32`;
* `image_lin.u8`, `image_log.u8`;
* derived scalars (θ, φ, b1, b2, α, uc_dim, n_points_y, dx/dy/dz);
* volumes, voxel/CGAL areas, percolation thresholds, max pore radii;
* skeleton point sets;
* `write_parameters` output;
* SVG sketch strings;
* post-processing outputs with a fixed seed. This needs a one-line, test-only seed hook added to the
  harness copy, not to `src/`.

Parameter matrix (about 400 cases, ~200 MB, stored with Git LFS or regenerated in CI):
* all 7 surfaces;
* level/vol-prop extremes;
* hkl from {001, 110, 111, 211, 3-25, -302, 0 6 4, 13 7 2};
* odd and even resolutions, including 1;
* non-square slices;
* positions ±;
* 1–4 membranes with ± distances and overlapping cases;
* every `channel_filled` pattern for 2 membranes;
* UC-scale ≠ 1 and Lonsdaleite with `uc_scale_c`.

### 9.3 Test layers

1. **Unit:**
   * `kernel_long` versus IML (via cffi), exhaustively in −30…30³ plus random up to ±500;
   * tables;
   * param-file round-trip, including reading C++-written files;
   * config parser;
   * batch range parsing.
2. **Parity, exact engine:** `np.array_equal` on every dumped array (T1). For T2 items: tolerance and
   topology checks.
3. **Rust ↔ Python reference:** Hypothesis property tests on random small grids (periodic and not,
   anisotropic spacing, odd and even sizes).
4. **Continuous engine:**
   * port the existing `tools-png` tests: orientation versus IML (9 cases), frame orthonormality, projection
     versus `spire_gyroid_211.png` with correlation > 0.9 and the 180°-rotation check (`proj[::-1, ::-1]`)
     < 0.3, watertight meshes, sheet validity;
   * add: all 7 surfaces produce closed meshes; exact signed distance versus brute-force dense
     sampling ±1 % of the voxel size; continuous volumes versus the C++ tables (±0.5 %).
5. **Cross-engine convergence:** at increasing resolution, the per-pixel mean absolute difference between
   `exact` and `continuous` projections (after normalising) decreases. Track and plot it in CI as a
   regression metric.
6. **GUI** (pytest-qt, offscreen): widget ranges and defaults, signal flow, autoupdate, membrane-table
   rules, batch-tab validation regexes, save/load dialogs (patched).
7. **CLI:** the `SPIRE_batch_tool` compat CLI against C++ outputs for the same command lines, comparing
   decoded PNG pixels and summary files byte for byte.
8. **Performance benchmarks** (pytest-benchmark) for the budgets in §6.1, run in CI with a regression
   threshold.

### 9.4 Acceptance criteria

* Every T1 artefact is equal for the whole matrix on x86-64 Linux.
* T2 artefacts are within tolerance.
* Every GUI control from the inventory is present with the same range and default.
* The feature matrix (§11) is all green.
* The continuous engine passes its tests and correlation checks for all 7 surfaces.

---

## 10. Milestones

| # | Milestone | Content | Est. |
|---|---|---|---|
| M0 ✅ | Scaffolding | Package layout, `pyproject` (maturin backend, `python-source = "python"`), Rust crate skeleton, CI (lint, mypy, pytest, wheels), reference Docker image, golden harness, first dumps | 3–4 d |
| M1 ✅ | Shared core | linalg, lattice (`kernel_long` + exhaustive IML test), orientation/frame, level sets + generated Fourier tables + libm parity strategy, lookup tables, image output, param files, config | 5–6 d |
| M2 ✅ | Exact engine: projection | voxel positions (Rust), FH EDT (Rust, bit-faithful), channel assignment, membranes, colouring, projection → **T1 projections for the whole matrix** | 5–7 d |
| M3 ✅ | Exact engine: measurements | volumes, voxel areas, merge_adjacent_channels, percolation (Rust), max pore radius, EDT periodic, mrct, surface points, exports; CGAL area option | 6–8 d |
| M4 ✅ | Thinning / networks | Rust homotopic thinning + Python reference, libstdc++ ordering emulation (done: T1) | 3–5 d |
| M5 ✅ | Continuous engine | move `_spire.py` in, 7 surfaces + gradients, non-cubic frame, SPIRE pixel grid, projection modes (count / supersample / ray), channel labels, continuous measurements, mesh export | 6–8 d |
| M6 ✅ | Batch + CLIs + post-processing | batch lib, compat CLI, new CLI, tables generator, imaging with C++ semantics | 4–5 d |
| M7 ✅ | GUI | PySide6 rebuild of all tabs, worker model, legend rendering, orientation SVG, engine switch, mesh export UI, diff view | 8–10 d |
| M8 ✅ | Hardening and release | docs (user guide, engine differences, API), benchmarks, packaging (wheels + PyInstaller app bundles for Win/macOS/Linux, replacing the old precompiled Windows binaries), migration notes | 3–4 d |

Total ≈ 45–55 working days for one developer. M2 is the critical path, because it unblocks the
measurements and the GUI. M5 can run in parallel with M3/M4.

---

## 11. Feature matrix (fill in during the port)

| Feature | C++ location | Port module | Tier | Status |
|---|---|---|---|---|
| 7 surface level sets | `level_sets.cpp` | `core.level_sets` | T1 | ✅ M1/M2 |
| Vol-prop ↔ level tables | `surface_areas_tables.hpp` | `core.tables` | T1 | ✅ M1 |
| θ/φ, kernel, b1/b2, α, periodicity | `surface_projection.cpp` 381–466, 975–1177 | `core.lattice` | T1 | ✅ M1 |
| Voxel positions | `set_up_points` | `engines.exact` + Rust | T1 | ✅ M2 |
| Grid / channel / membranes | `set_grid` | `engines.exact` | T1 | ✅ M2 |
| Channel fill colouring | `compute_projection`, `set_channel_color` | `engines.exact` | T1 | ✅ M2 |
| Projection | `project_grid` | both engines | T1 / C | ✅ exact M2; continuous M5 (count / supersample / ray) |
| LIN/LOG/invert 8-bit image, PNG, PGM | `get_image`, `write_png`, `img_out` | `core.image` | T1 | ✅ M1 |
| Parameter file write/read | `write/read_parameters` | `core.paramfile` | T1 | ✅ M1 |
| Config file | `global_settings.hpp` | `config` | T1 | ✅ M1 (unit tests) |
| Setters with clamps and messages, set/get by name | `surface_projection.cpp` 1720–2175 | `params` | T1 | ◐ M1 (unit tests; golden via the cases' setup order) |
| Set slice to UC / primitive UC | `set_slice_to_uc(0.1)`, `set_slice_to_primitive_uc` | `core.lattice` | T1 | ✅ M1 |
| Merge adjacent channels | `merge_adjacent_channels` | `measure` | T1 | ✅ M3 |
| Volumes | `compute_volume` | `measure` | T1 | ✅ M3 |
| Areas: voxel faces / CGAL / mesh | `compute_surface_area` | `measure` | T1 / T2 / C | ✅ voxel faces M3 (T1); mesh M5 (continuous); CGAL M8 (cargo feature `cgal`; jitter bit-exact, T2: CGAL's address-dependent tie-breaking, `cgal_areas.json`) |
| Percolation threshold (periodic / not), max pore radius | `compute_percolation_threshold` | `measure` (scipy.ndimage labelling; a Rust kernel is not needed: 0.4 s at 76³) | T1 | ✅ M3 (scipy labelling + exact binary search; undefined case per §4.2) |
| Topological network, min channel diameter, width distribution | `compute_channel_network` … | Rust + `measure` | T2 | ✅ M4 (T1, incl. point order) |
| Max-radius-covering transform | `distance_transform::compute_max_radius_covering` | Rust | T1 | ✅ M4 (golden) |
| Exports: grid, surface points, network, mrct | `print_*` | `cli export`, GUI Export | T1 | ✅ M4 (byte-identical text) |
| Post-processing: blur, noise, grains, mix, invert | `img_manip.cpp` | `imaging` | T1 (seeded) / T3 | ✅ M6 (byte-identical to the C++ with the same seed: `random.npz` probe) |
| Batch: lists, ranges, odometer, hkl de-dup, summary | `batch_lib.cpp`, `qt_gui.hpp` | `batch` | T1 | ✅ M6 (descending ranges count down instead of looping forever; the GUI batch runs on a copy of the parameters) |
| Batch tool CLI incl. random mode, skip, faulty log, post-processing mode | `batch_tool.cpp` | `cli.batch_compat` | T1 | ✅ M6 (images, summaries, faulty logs identical to the C++ tool: `batch/batch.json`; `spire batch` adds `--jobs`) |
| Lookup-table generator | `get_channel_proportions.cpp` | `tablegen`, `spire tables` | T1 | ✅ M6 (`vols_Lonsdaleite.dat` byte-identical; any type) |
| Orientation SVG sketch | `slice_orientation_visualisation.cpp`, `drawme`, `svglib` | `gui.orientation_svg` | T1 (string) | ✅ M7 (byte-identical SVG strings: `gui/orientation.json`) |
| Unit-cell overlay | `draw_unitcell` | `gui.render` | T3 | ✅ M7 (same integer pixel arithmetic, unit tests) |
| Parameter legend in PNG margin | `save_png_legend` | `gui.render` | T2 | ✅ M7 (same layout maths; glyphs depend on the platform font) |
| GUI tabs, widgets, tooltips, status bar | `qt_gui.cpp` | `gui.window` | T3 | ✅ M7 (all tabs; tooltips generated from `sp_gui_tooltips.h`; UC-z scale enabled for Lonsdaleite, see §4.2) |
| Background computation, busy indicators, autoupdate | `qt_gui.cpp` threads | `gui.workers` | T3 | ✅ M7 (serial worker per role, parameter snapshots, cancellation) |
| **New:** engine switch, continuous projection modes, 3D mesh export, diff view, seeded post-processing, library API | — | — | — | ✅ M5–M7: engine switch, continuous modes, mesh export, library API, seeded post-processing, `spire` CLI, parallel batches; diff view and GUI controls for all of these ✅ M7 |

---

## 12. Risks and open questions

1. **libm and NumPy SIMD differences** could break T1 at window edges. Mitigated by evaluating in Rust
   with the system libm (§3.2). Residual risk on non-glibc platforms (macOS, Windows): T1 is guaranteed on
   Linux/x86-64 only, and elsewhere differences are counted and reported.
2. **IML kernel for large hkl.** The closed form is verified only on a small set. The exhaustive test
   against IML via cffi closes this.
3. **Thinning tie order** (§6.3). Resolved: libstdc++ order emulated, T1.
4. **CGAL bindings** may not expose custom priorities. Fallback is a tiny C++ shim. The continuous
   engine's mesh area is the recommended replacement anyway.
5. **Memory** at the 600 × 600 × 250 maximum. Lazy `points`, int8 working arrays, and chunked evaluation
   along y.
6. **Upstream bugs** (§4.2): each one is "replicate", "pin" or "fix + document". Decisions are listed;
   the user can change them before M2.
7. **Licensing:** the port is a derivative of GPLv3 SPIRE, so it is GPLv3. `tools-png/_spire.py` code moved
   into the port is relicensed GPLv3 by its owner (same author). PySide6 is LGPL, which is compatible.
8. **Open question for the owner:** should `tools-png`'s *SPIRE 3D model* tool eventually import
   `spire.engines.continuous` instead of carrying `_spire.py`? That would extend the MISTER PLIS
   tool to all 7 surfaces for free. The `tools-png` boundary test would allow it (it only polices
   `mister_plis.*` and `tools.*` imports), but it adds an external dependency. Proposed: decide after M5.
