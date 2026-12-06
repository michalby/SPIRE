# The two engines

Both engines take the same parameters and give results in the same form: a `float32` projection,
8-bit images through the same LIN/LOG scaling, and the same channel numbering. You choose one with
`engine=` in the library, `--engine` on the command line or the Engine selector in the app.

## `exact`: SPIRE's algorithm

A step-by-step port of `surface_projection::compute_projection` and SPIRE's measurements:

1. Voxel positions in the rotated slice frame, stored as `float`, as in SPIRE.
2. The level set at every voxel. Voxels with `|f − c| <` `level_min_width` form the main membrane shell.
3. A Felzenszwalb–Huttenlocher distance transform from that shell, in single precision. Its large
   distances saturate, as SPIRE's do.
4. Channels and further membranes from those voxel distances, then filled channels.
5. The projection: the number of filled voxels in each column.

Membrane areas use CGAL's advancing-front reconstruction when the kernels are built with the `cgal`
feature. This is SPIRE's default build: the same jittered surface voxels, priority and triangle sum.
Otherwise they use the voxel-face count of a SPIRE build without CGAL, which overestimates curved areas
(Gyroid unit cell: about 3.24 with CGAL, 4.70 with voxel faces; the minimal surface itself is about 3.09).

The port keeps SPIRE's types, loop order and rounding, including its known quirks (see
[migration](migration.md#behaviour-kept-from-spire)). Projections, measurements, exports, batch
outputs, lookup tables and the orientation sketch are compared with output of the unchanged C++ code
built from this repository. On x86-64 Linux they are **bit-for-bit identical**. The exception is CGAL
areas: CGAL breaks ties by memory address, so even the C++ result depends on the heap layout. Usually the
difference is ~1e-15, but for nearly regular point sets (Σ⁺ rods in the test cases) a different
triangulation can change the area by up to 0.4 %. The golden files are
in `tests/parity/golden/`; [`tools/golden/`](../tools/golden/README.md) shows how to regenerate them.

Use it to reproduce published figures, to continue old batches or to compare with SPIRE numbers.

### Speed

The image needs only the column sums of the coloured grid, so the port differs from SPIRE in three ways.
None of them changes a single voxel:

- SPIRE runs a second distance transform on the membrane grid before colouring and never uses it for the
  image. The port skips it (`compute_projection(..., with_dist2=True)` still computes it).
- Channel labels, membranes, colours and the z-sum are one parallel Rust pass (`spire._kernels.compose`),
  without grid-sized float64 temporaries.
- The shell and its distance map depend only on the surface, slice and resolution. `ShellCache` keeps them,
  so changing a membrane or a fill reuses them; the app does this.

At 600 × 600 × 250 voxels on an Apple M-series machine: 3.1 s before, 1.1 s now, and 65 ms after a
membrane or fill change.

## `continuous`: the distance-field method

This is the method of the MISTER PLIS *SPIRE 3D model* tool (`tools-png/_spire.py`), extended to all
seven surfaces and SPIRE's full parameter set:

1. Sample `f − c` around the slice. The marching-cubes vertices of `f = c` serve as seeds.
2. At each node, the nearest seed (k-d tree), refined by Newton steps to the foot point on the
   analytic surface. The result is the **true signed distance** to the surface, positive where `f ≤ c`,
   as in SPIRE.
3. The membranes and filled channels become intervals of that distance, merged into one implicit solid.
4. The projection of that solid, in one of three modes:
   - `count`: solid nodes per column, like SPIRE. On the default `spire` grid, which uses the same nodes as
     `exact`, the two engines can be compared pixel by pixel.
   - `supersample`: `samples` sub-nodes per voxel along the view; anti-aliased.
   - `ray`: the path length through the solid along each pixel ray. This is the "true" projection,
     and it does not depend on the resolution along the view.

The same solid gives the closed 3D model (`spire mesh` and Export → 3D model). The image and the model
therefore show exactly the same structure.

The measurements use the same distance field:

- volumes: sub-voxel coverage;
- areas: from the triangle mesh, which replaces SPIRE's optional CGAL reconstruction;
- percolation thresholds and pore radii: from distances to the analytic surface.

## How the results differ

The differences are by design:

- **Membrane width.** `exact` builds the main membrane as a voxel shell `|f − c| < 0.05`. That is a
  level-set width, not a length. The shell is then grown with a voxel distance transform. Its effective
  width is roughly `w` plus the shell, and it varies with resolution and with the position in the unit
  cell. `continuous` uses the true width `w` everywhere.
- **Distances.** `exact` distances are measured to the voxelised shell, and they are quantised and
  saturated. `continuous` distances go to the analytic surface.
- **Images.** At low resolution, `continuous` images are thinner and smoother. The two engines converge as
  the resolution grows. At 48 voxels, the test suite requires at least 90 % of voxels to get the same
  channel and the same membrane label in both engines, for every surface.
- **Speed.** `exact` takes about 0.2–0.7 s for the app's default view; `continuous` takes 2–6 s
  ([benchmarks](benchmarks.md)).

The app's **difference view** computes both engines and shows where they disagree.

## Which one to use

| You want… | Use |
|---|---|
| the same images and numbers as SPIRE, or to continue SPIRE batches | `exact` |
| membrane widths that are true lengths, and images that depend little on resolution | `continuous` (`ray` or `supersample`) |
| a 3D-printable model that matches the image | `continuous` |
| many images fast | `exact` |
