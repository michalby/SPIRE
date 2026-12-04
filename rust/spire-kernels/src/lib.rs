//! Native kernels for the SPIRE Python port (PORTING_PLAN.md §6.2).
//!
//! Every function here has a slow, readable pure-Python reference in `spire._reference`;
//! property tests compare the two, parity tests compare both with the C++ build.
use pyo3::prelude::*;

/// Version of the kernel crate, used by `spire._native` to detect a stale build.
#[pyfunction]
fn kernels_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kernels_version, m)?)?;
    Ok(())
}
