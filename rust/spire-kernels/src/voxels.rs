//! Level-set evaluation on SPIRE's voxel positions (src/level_sets.cpp, set_up_points, set_grid).
//!
//! `f64::sin`/`f64::cos` call the platform libm (glibc on Linux), like the C++ build.
use crate::fourier_tables::{Series, BETA_M, LONSDALEITE, SIGMA_P};
use rayon::prelude::*;
use std::sync::OnceLock;

/// A series with its distinct trig factors listed once, so each is evaluated once per voxel.
/// The products and the sum keep the source order, so results are bit-identical to `series_naive`.
struct Prepared {
    const_negative: bool,
    constant: f64,
    factors: Vec<(u8, u8, u8)>,
    terms: Vec<(bool, f64, Vec<usize>)>,
}

fn prepare(s: &Series) -> Prepared {
    let mut factors: Vec<(u8, u8, u8)> = Vec::new();
    let mut terms = Vec::new();
    for t in s.terms {
        let idx = t
            .factors
            .iter()
            .map(|f| match factors.iter().position(|g| g == f) {
                Some(i) => i,
                None => {
                    factors.push(*f);
                    factors.len() - 1
                }
            })
            .collect();
        terms.push((t.negative, t.coef, idx));
    }
    Prepared {
        const_negative: s.const_negative,
        constant: s.constant,
        factors,
        terms,
    }
}

fn prepared(which: u8) -> &'static Prepared {
    static P: [OnceLock<Prepared>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    match which {
        3 => P[0].get_or_init(|| prepare(&LONSDALEITE)),
        5 => P[1].get_or_init(|| prepare(&BETA_M)),
        _ => P[2].get_or_init(|| prepare(&SIGMA_P)),
    }
}

fn series(p: &Prepared, xyz: [f64; 3], inv_a: [f64; 3]) -> f64 {
    let mut vals = [0f64; 64];
    for (i, &(func, mult, axis)) in p.factors.iter().enumerate() {
        let ax = axis as usize;
        let arg = if mult == 0 {
            inv_a[ax] * xyz[ax]
        } else {
            (mult as f64 * inv_a[ax]) * xyz[ax]
        };
        vals[i] = if func == 0 { arg.sin() } else { arg.cos() };
    }
    let mut acc = if p.const_negative {
        -p.constant
    } else {
        p.constant
    };
    for (neg, coef, idx) in &p.terms {
        let mut prod = *coef;
        for &i in idx {
            prod *= vals[i];
        }
        if *neg {
            acc -= prod;
        } else {
            acc += prod;
        }
    }
    acc
}

/// Literal evaluation (every factor recomputed), kept for tests.
pub fn series_naive(s: &Series, xyz: [f64; 3], inv_a: [f64; 3]) -> f64 {
    let mut acc = if s.const_negative {
        -s.constant
    } else {
        s.constant
    };
    for t in s.terms {
        let mut prod = t.coef;
        for &(func, mult, axis) in t.factors {
            let ax = axis as usize;
            let arg = if mult == 0 {
                inv_a[ax] * xyz[ax]
            } else {
                (mult as f64 * inv_a[ax]) * xyz[ax]
            };
            prod *= if func == 0 { arg.sin() } else { arg.cos() };
        }
        if t.negative {
            acc -= prod;
        } else {
            acc += prod;
        }
    }
    acc
}

pub fn level(t: u8, x: f64, y: f64, z: f64, a: [f64; 3]) -> f64 {
    match t {
        0 => {
            (a[0] * x).sin() * (a[1] * y).cos()
                + (a[1] * y).sin() * (a[2] * z).cos()
                + (a[0] * x).cos() * (a[2] * z).sin()
        }
        1 => {
            (a[0] * x).cos() * (a[1] * y).cos() * (a[2] * z).cos()
                - (a[0] * x).sin() * (a[1] * y).sin() * (a[2] * z).sin()
        }
        2 => (a[0] * x).cos() + (a[1] * y).cos() + (a[2] * z).cos(),
        3 | 5 | 6 => series(prepared(t), [x, y, z], a),
        4 => {
            2.0 * ((a[0] * x).cos() * (a[1] * y).cos()
                + (a[2] * z).cos() * (a[0] * x).cos()
                + (a[1] * y).cos() * (a[2] * z).cos())
                - ((2.0 * a[0] * x).cos() + (2.0 * a[1] * y).cos() + (2.0 * a[2] * z).cos())
        }
        _ => f64::NAN,
    }
}

/// Voxel position (as stored: f32) for axis values `jx, iy, kz` and the rotated frame.
#[inline]
pub fn position(jx: f64, iy: f64, kz: f64, n: &[[f64; 3]; 3]) -> [f32; 3] {
    let [nx, ny, nz] = n;
    [
        (jx * nx[0] + iy * ny[0] + kz * nz[0]) as f32,
        (jx * nx[1] + iy * ny[1] + kz * nz[1]) as f32,
        (jx * nx[2] + iy * ny[2] + kz * nz[2]) as f32,
    ]
}

/// Level-set values (f64) at every voxel, layout `z + x*nz + y*nz*nx`.
pub fn levels(
    t: u8,
    jx: &[f64],
    iy: &[f64],
    kz: &[f64],
    frame: &[[f64; 3]; 3],
    inv_a: [f64; 3],
) -> Vec<f64> {
    let (nx, nz) = (jx.len(), kz.len());
    let mut out = vec![0f64; iy.len() * nx * nz];
    out.par_chunks_mut((nx * nz).max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..nx {
                for z in 0..nz {
                    let p = position(jx[x], iy[y], kz[z], frame);
                    row[z + x * nz] = level(t, p[0] as f64, p[1] as f64, p[2] as f64, inv_a);
                }
            }
        });
    out
}

/// First part of `set_grid`: membrane shell (`grid`) and channel sign, without storing levels.
#[allow(clippy::too_many_arguments)]
pub fn classify(
    t: u8,
    jx: &[f64],
    iy: &[f64],
    kz: &[f64],
    frame: &[[f64; 3]; 3],
    inv_a: [f64; 3],
    level_c: f64,
    min_width: f64,
) -> (Vec<i16>, Vec<i16>) {
    let (nx, nz) = (jx.len(), kz.len());
    let total = iy.len() * nx * nz;
    let mut grid = vec![0i16; total];
    let mut channel = vec![0i16; total];
    grid.par_chunks_mut((nx * nz).max(1))
        .zip(channel.par_chunks_mut((nx * nz).max(1)))
        .enumerate()
        .for_each(|(y, (g, c))| {
            for x in 0..nx {
                for z in 0..nz {
                    let p = position(jx[x], iy[y], kz[z], frame);
                    let lv = level(t, p[0] as f64, p[1] as f64, p[2] as f64, inv_a);
                    let i = z + x * nz;
                    if lv <= level_c + min_width && lv > level_c - min_width {
                        g[i] = 1;
                    }
                    c[i] = if lv > level_c { -1 } else { 1 };
                }
            }
        });
    (grid, channel)
}

/// Voxel positions (only for export / tests; large).
pub fn points(jx: &[f64], iy: &[f64], kz: &[f64], frame: &[[f64; 3]; 3]) -> Vec<f32> {
    let (nx, nz) = (jx.len(), kz.len());
    let mut out = vec![0f32; iy.len() * nx * nz * 3];
    out.par_chunks_mut((nx * nz * 3).max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..nx {
                for z in 0..nz {
                    let p = position(jx[x], iy[y], kz[z], frame);
                    row[3 * (z + x * nz)..3 * (z + x * nz) + 3].copy_from_slice(&p);
                }
            }
        });
    out
}

/// Value and analytic gradient of a Fourier-series surface (3 = Lonsdaleite, 5 = β-M, 6 = Σ⁺) at one
/// Cartesian point, term by term. Used by the continuous engine's Newton refinement, which needs no bit
/// parity; the value keeps the same operand order as `series`.
pub fn series_value_grad(which: u8, xyz: [f64; 3], inv_a: [f64; 3]) -> (f64, [f64; 3]) {
    let p = prepared(which);
    let mut vals = [0f64; 64];
    let mut ders = [0f64; 64];
    for (i, &(func, mult, axis)) in p.factors.iter().enumerate() {
        let ax = axis as usize;
        let k = if mult == 0 {
            inv_a[ax]
        } else {
            mult as f64 * inv_a[ax]
        };
        let (s, c) = (k * xyz[ax]).sin_cos();
        if func == 0 {
            vals[i] = s;
            ders[i] = k * c;
        } else {
            vals[i] = c;
            ders[i] = -k * s;
        }
    }
    let mut acc = if p.const_negative {
        -p.constant
    } else {
        p.constant
    };
    let mut g = [0f64; 3];
    for (neg, coef, idx) in &p.terms {
        let sgn = if *neg { -*coef } else { *coef };
        let mut prod = *coef;
        for &i in idx {
            prod *= vals[i];
        }
        if *neg {
            acc -= prod;
        } else {
            acc += prod;
        }
        for (a, &i) in idx.iter().enumerate() {
            let mut d = sgn * ders[i];
            for (b, &j) in idx.iter().enumerate() {
                if a != b {
                    d *= vals[j];
                }
            }
            g[p.factors[i].2 as usize] += d;
        }
    }
    (acc, g)
}

/// [`series_value_grad`] for `n` points (`xyz` interleaved); returns values and interleaved gradients
/// (empty without `with_grad`: then only the values are computed, as `series` does).
pub fn series_value_grad_many(
    which: u8,
    xyz: &[f64],
    inv_a: [f64; 3],
    with_grad: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = xyz.len() / 3;
    let mut vals = vec![0f64; n];
    if !with_grad {
        let p = prepared(which);
        vals.par_iter_mut().enumerate().for_each(|(i, v)| {
            *v = series(p, [xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]], inv_a);
        });
        return (vals, Vec::new());
    }
    let mut grads = vec![0f64; 3 * n];
    vals.par_iter_mut()
        .zip(grads.par_chunks_mut(3))
        .enumerate()
        .for_each(|(i, (v, g))| {
            let (val, gr) =
                series_value_grad(which, [xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]], inv_a);
            *v = val;
            g.copy_from_slice(&gr);
        });
    (vals, grads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_series_is_bit_identical() {
        let a = [std::f64::consts::TAU, 3.627598728468436, 3.626274155094488];
        let mut seed = 12345u64;
        for _ in 0..20000 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((seed >> 11) as f64 / (1u64 << 53) as f64) * 4.0 - 2.0;
            let y = x * 1.7 - 0.3;
            let z = -x * 0.9 + 0.11;
            for (t, s) in [(3u8, &LONSDALEITE), (5, &BETA_M), (6, &SIGMA_P)] {
                assert_eq!(
                    level(t, x, y, z, a).to_bits(),
                    series_naive(s, [x, y, z], a).to_bits()
                );
            }
        }
    }

    #[test]
    fn series_gradient_matches_finite_differences() {
        let a = [
            2.0 * std::f64::consts::PI / 1.3,
            2.0 * std::f64::consts::PI / 2.1,
            2.0 * std::f64::consts::PI / 1.7,
        ];
        for which in [3u8, 5, 6] {
            for &p in &[[0.11, 0.37, -0.52], [1.9, -0.4, 0.73]] {
                let (v, g) = super::series_value_grad(which, p, a);
                assert_eq!(v, super::level(which, p[0], p[1], p[2], a));
                for ax in 0..3 {
                    let h = 1e-6;
                    let (mut lo, mut hi) = (p, p);
                    lo[ax] -= h;
                    hi[ax] += h;
                    let fd = (super::level(which, hi[0], hi[1], hi[2], a)
                        - super::level(which, lo[0], lo[1], lo[2], a))
                        / (2.0 * h);
                    assert!(
                        (fd - g[ax]).abs() < 1e-5 * (1.0 + g[ax].abs()),
                        "{which} {ax}: {fd} vs {}",
                        g[ax]
                    );
                }
            }
        }
    }
}
