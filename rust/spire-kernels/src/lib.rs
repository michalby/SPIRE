//! Native kernels for the SPIRE Python port (PORTING_PLAN.md §6.2).
//!
//! Every function here has a slow, readable pure-Python reference in `spire._reference`;
//! property tests compare the two, parity tests compare both with the C++ build.
// Literal ports of the C++ loops are kept readable side by side with the original.
#![allow(clippy::manual_memcpy, clippy::needless_range_loop)]

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub mod channels;
pub mod edt;
pub mod mrct;
pub mod thinning;
pub mod usetemu;
#[rustfmt::skip]
pub mod fourier_tables;
pub mod voxels;

/// Version of the kernel crate, used by `spire._native` to detect a stale build.
#[pyfunction]
fn kernels_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

fn frame_from(v: Vec<f64>) -> PyResult<[[f64; 3]; 3]> {
    if v.len() != 9 {
        return Err(PyValueError::new_err(
            "frame must have 9 values (nx, ny, nz rows)",
        ));
    }
    Ok([[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]])
}

/// Squared EDT, bit-faithful to `distance_transform<short, float>` (3-D, layout z + x*nz + y*nz*nx).
#[pyfunction]
#[pyo3(signature = (img, dims, spacing, periodic))]
fn edt_sq<'py>(
    py: Python<'py>,
    img: PyReadonlyArray1<'py, i16>,
    dims: [usize; 3],
    spacing: [f64; 3],
    periodic: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let data = img.as_slice()?.to_vec();
    if data.len() != dims[0] * dims[1] * dims[2] {
        return Err(PyValueError::new_err("img size does not match dims"));
    }
    let out = py.allow_threads(|| edt::edt_3d(&data, dims, spacing, periodic));
    Ok(out.into_pyarray(py))
}

/// One line of `do_distance_transform` (for tests).
#[pyfunction]
fn edt_line<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray1<'py, f32>,
    periodic: bool,
    pixsize: f64,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    Ok(edt::edt_1d(grid.as_slice()?, periodic, pixsize).into_pyarray(py))
}

/// Membrane shell and channel sign (first part of `set_grid`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn classify<'py>(
    py: Python<'py>,
    surface: u8,
    jx: PyReadonlyArray1<'py, f64>,
    iy: PyReadonlyArray1<'py, f64>,
    kz: PyReadonlyArray1<'py, f64>,
    frame: Vec<f64>,
    inv_a: [f64; 3],
    level: f64,
    min_width: f64,
) -> PyResult<(Bound<'py, PyArray1<i16>>, Bound<'py, PyArray1<i16>>)> {
    let f = frame_from(frame)?;
    let (jx, iy, kz) = (
        jx.as_slice()?.to_vec(),
        iy.as_slice()?.to_vec(),
        kz.as_slice()?.to_vec(),
    );
    let (g, c) =
        py.allow_threads(|| voxels::classify(surface, &jx, &iy, &kz, &f, inv_a, level, min_width));
    Ok((g.into_pyarray(py), c.into_pyarray(py)))
}

/// Level-set values at every voxel (f64).
#[pyfunction]
fn levels<'py>(
    py: Python<'py>,
    surface: u8,
    jx: PyReadonlyArray1<'py, f64>,
    iy: PyReadonlyArray1<'py, f64>,
    kz: PyReadonlyArray1<'py, f64>,
    frame: Vec<f64>,
    inv_a: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let f = frame_from(frame)?;
    let (jx, iy, kz) = (
        jx.as_slice()?.to_vec(),
        iy.as_slice()?.to_vec(),
        kz.as_slice()?.to_vec(),
    );
    let out = py.allow_threads(|| voxels::levels(surface, &jx, &iy, &kz, &f, inv_a));
    Ok(out.into_pyarray(py))
}

/// Voxel positions as float32 (x, y, z interleaved).
#[pyfunction]
fn points<'py>(
    py: Python<'py>,
    jx: PyReadonlyArray1<'py, f64>,
    iy: PyReadonlyArray1<'py, f64>,
    kz: PyReadonlyArray1<'py, f64>,
    frame: Vec<f64>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let f = frame_from(frame)?;
    let out = voxels::points(jx.as_slice()?, iy.as_slice()?, kz.as_slice()?, &f);
    Ok(out.into_pyarray(py))
}

/// Level-set value at one point (f64 inputs, as the C++ promotes the float positions).
#[pyfunction]
fn level_at(surface: u8, x: f64, y: f64, z: f64, inv_a: [f64; 3]) -> f64 {
    voxels::level(surface, x, y, z, inv_a)
}

/// Value and gradient of a Fourier-series surface (3, 5 or 6) at `n` Cartesian points (interleaved
/// x, y, z); for the continuous engine. Returns `(values[n], gradients[3n])`, the gradients empty
/// unless `with_grad`.
#[pyfunction]
#[pyo3(signature = (surface, xyz, inv_a, with_grad=true))]
#[allow(clippy::type_complexity)]
fn series_value_grad<'py>(
    py: Python<'py>,
    surface: u8,
    xyz: PyReadonlyArray1<'py, f64>,
    inv_a: [f64; 3],
    with_grad: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    if !matches!(surface, 3 | 5 | 6) {
        return Err(PyValueError::new_err(
            "surface must be a Fourier series (3, 5 or 6)",
        ));
    }
    let data = xyz.as_slice()?;
    if data.len() % 3 != 0 {
        return Err(PyValueError::new_err("xyz length must be a multiple of 3"));
    }
    let (v, g) =
        py.allow_threads(|| voxels::series_value_grad_many(surface, data, inv_a, with_grad));
    Ok((v.into_pyarray(py), g.into_pyarray(py)))
}

#[cfg(feature = "cgal")]
extern "C" {
    fn spire_afsr_area(xyz: *const f64, n: usize, bound: f64, n_facets: *mut usize) -> f64;
}

/// CGAL advancing-front reconstruction of the (already jittered) membrane points and the area of its
/// triangles, as SPIRE's `compute_surface_area` with USE_CGAL. Returns `(area, number of facets)`.
#[cfg(feature = "cgal")]
#[pyfunction]
fn afsr_area(py: Python<'_>, xyz: PyReadonlyArray1<'_, f64>, bound: f64) -> PyResult<(f64, usize)> {
    let data = xyz.as_slice()?.to_vec();
    if data.len() % 3 != 0 {
        return Err(PyValueError::new_err("xyz length must be a multiple of 3"));
    }
    let n = data.len() / 3;
    let mut facets = 0usize;
    // SAFETY: `data` holds 3n doubles and outlives the call; the shim only reads it.
    let area =
        py.allow_threads(|| unsafe { spire_afsr_area(data.as_ptr(), n, bound, &mut facets) });
    if area.is_nan() {
        return Err(PyValueError::new_err("CGAL surface reconstruction failed"));
    }
    Ok((area, facets))
}

/// `distance_transform::compute_max_radius_covering`; `dims` = [nx, ny, nz], `pix` = [dx, dy, dz].
#[pyfunction]
fn max_radius_covering<'py>(
    py: Python<'py>,
    dmap: PyReadonlyArray1<'py, f32>,
    dims: [usize; 3],
    pix: [f64; 3],
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let data = dmap.as_slice()?.to_vec();
    if data.len() != dims[0] * dims[1] * dims[2] {
        return Err(PyValueError::new_err("dmap size does not match dims"));
    }
    let out = py.allow_threads(|| mrct::max_radius_covering(&data, dims, pix));
    Ok(out.into_pyarray(py))
}

/// `homotopic_thinning<short>::find_channel_skeleton` for each id in `ch_ids`, in turn on the same image
/// (as `compute_channel_network` does). Skeletons are in C++ `unordered_set` iteration order.
#[pyfunction]
fn channel_skeletons<'py>(
    py: Python<'py>,
    image: PyReadonlyArray1<'py, i16>,
    dmap: PyReadonlyArray1<'py, f32>,
    dims: [usize; 3],
    ch_ids: Vec<i16>,
) -> PyResult<Vec<Bound<'py, PyArray1<u32>>>> {
    let mut img = image.as_slice()?.to_vec();
    let d = dmap.as_slice()?.to_vec();
    let n = dims[0] * dims[1] * dims[2];
    if img.len() != n || d.len() != n {
        return Err(PyValueError::new_err("image/dmap size does not match dims"));
    }
    if dims.iter().any(|&k| k < 3) {
        return Err(PyValueError::new_err(
            "homotopic thinning needs at least 3 voxels along every axis (SPIRE is undefined below)",
        ));
    }
    let out = py.allow_threads(|| {
        ch_ids
            .iter()
            .map(|&c| thinning::find_channel_skeleton(&mut img, &d, dims, c))
            .collect::<Vec<_>>()
    });
    Ok(out.into_iter().map(|v| v.into_pyarray(py)).collect())
}

/// Channels, membranes, colouring and the z-sum in one pass (see `channels.rs`).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn compose<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray1<'py, i16>,
    sign: PyReadonlyArray1<'py, i16>,
    dmap: PyReadonlyArray1<'py, f32>,
    membranes: Vec<f64>,
    filled: Vec<i32>,
    dims: [usize; 3],
) -> PyResult<(
    Bound<'py, PyArray1<i16>>,
    Bound<'py, PyArray1<i16>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let n = dims[0] * dims[1] * dims[2];
    let (g, s, d) = (grid.as_slice()?, sign.as_slice()?, dmap.as_slice()?);
    if g.len() != n || s.len() != n || d.len() != n {
        return Err(PyValueError::new_err("array sizes do not match dims"));
    }
    if membranes.len() < 2 || !membranes.len().is_multiple_of(2) {
        return Err(PyValueError::new_err(
            "membranes must be (distance, width) pairs, at least one",
        ));
    }
    let (go, co, pr) = py.allow_threads(|| channels::compose(g, s, d, &membranes, &filled, dims));
    Ok((
        go.into_pyarray(py),
        co.into_pyarray(py),
        pr.into_pyarray(py),
    ))
}

#[pymodule]
fn _kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kernels_version, m)?)?;
    m.add_function(wrap_pyfunction!(edt_sq, m)?)?;
    m.add_function(wrap_pyfunction!(edt_line, m)?)?;
    m.add_function(wrap_pyfunction!(classify, m)?)?;
    m.add_function(wrap_pyfunction!(compose, m)?)?;
    m.add_function(wrap_pyfunction!(levels, m)?)?;
    m.add_function(wrap_pyfunction!(points, m)?)?;
    m.add_function(wrap_pyfunction!(level_at, m)?)?;
    m.add_function(wrap_pyfunction!(series_value_grad, m)?)?;
    m.add_function(wrap_pyfunction!(max_radius_covering, m)?)?;
    m.add_function(wrap_pyfunction!(channel_skeletons, m)?)?;
    #[cfg(feature = "cgal")]
    m.add_function(wrap_pyfunction!(afsr_area, m)?)?;
    Ok(())
}
