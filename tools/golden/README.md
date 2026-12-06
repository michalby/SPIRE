# Golden data from the C++ build

`spire_golden` links the **unchanged** sources in `../../src` (no Qt) and dumps internal arrays
for the parity tests of the Python port. It is test-only and never shipped.

Build (needs GMP, OpenBLAS, libpng, Boost headers; CGAL optional):

```bash
cmake -S tools/golden -B build-golden -DCMAKE_BUILD_TYPE=Release
cmake --build build-golden -j
```

Regenerate the committed data (small matrix, ~8 MB):

```bash
python3 tools/golden/make_golden.py --harness build-golden/spire_golden --out tests/parity/golden
```

`--full` produces the 4× resolution matrix for CI artefacts. The same build is available as a
Docker image (`tools/golden/Dockerfile`).

Bit-exactness notes (PORTING_PLAN.md §3.1.6): built with `-O3 -ffp-contract=off`, no
`-march=native`, on x86-64 glibc. The harness does not read `global_settings.conf`, so
`level_min_width` is the built-in default 0.05.

Output per case (`tests/parity/golden/case_NNN.npz`): `grid`, `channel` (int16), `dist2`
(float32, EDT #2), `projection` (float32), `img_{lin,log}[_inv]` (uint8), `params_txt`
(`write_parameters` bytes), `points` (float32, small cases only). Derived scalars and
measurements are in `index.json`. The harness also has an `edt` mode for standalone EDT tests.

`-DGOLDEN_USE_CGAL=ON` builds the variant the GUI uses. On the committed matrix it differs from
the plain build **only** in `surface_area` (CGAL instead of voxel faces): every array, image and
other scalar is identical, so the extra CGAL/Boost headers do not change which `sqrt`/`log`
overloads the projection code uses.

## Batch tool, post-processing, random numbers, tables (M6)

The same CMake project also builds the unchanged C++ `batch_tool` (`spire_batch_tool`) and
`get_channel_proportions` (`spire_channel_proportions`).

```bash
python3 tools/golden/make_random_golden.py        # g++ only: tests/parity/golden/random.npz
python3 tools/golden/make_batch_golden.py --tool build-golden/spire_batch_tool   # golden/batch/batch.json
(cd tests/parity/golden/batch && ../../../../build-golden/spire_channel_proportions)  # vols_Lonsdaleite.dat (~2 min)
```

* `random.npz`: `std::mt19937`, `generate_canonical`, `uniform_real`, `normal` and `uniform_int` draws
  (`tools/codegen/random_probe.cpp`), and every `img_manip.cpp` function on a fixed image
  (`tools/codegen/imaging_probe.cpp`). `img_manip.cpp` seeds from the clock, so the script compiles a
  temporary copy in which only that expression is replaced by a fixed seed.
* `batch/batch.json`: summaries, faulty logs and image digests of three batch-tool runs (ordered;
  random; random with rejected values). Random mode seeds from `time(NULL)`, which a preloaded `time()`
  pins; the Python tool gets the same value through `--seed`.
