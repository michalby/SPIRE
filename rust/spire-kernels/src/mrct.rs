//! `distance_transform::compute_max_radius_covering` (distance_transform.cpp:594-677).
//!
//! Voxels are visited in descending order of the squared distance; every voxel inside the
//! (periodic) ball of radius `sqrt(d)` around it that is not yet marked gets that radius.
//! Ties have equal radii, so their order does not change the result.
//! Where rounding makes `r*r - (p*p*k)*k` slightly negative the C++ takes `sqrt` of a negative
//! number (undefined behaviour downstream); the port clamps it to 0.

fn radius_limit(r: f64, p: f64) -> i64 {
    (r / p) as i64 // trunc, as int()
}

/// `dmap` uses the layout z + x*nz + y*nz*nx; `dims` = [nx, ny, nz], `pix` = [dx, dy, dz].
pub fn max_radius_covering(dmap: &[f32], dims: [usize; 3], pix: [f64; 3]) -> Vec<f32> {
    let (nx, ny, nz) = (dims[0] as i64, dims[1] as i64, dims[2] as i64);
    let mut out = vec![0f32; dmap.len()];
    let mut marked = vec![false; dmap.len()];
    let mut order: Vec<u32> = (0..dmap.len() as u32)
        .filter(|&i| (dmap[i as usize] as f64).abs() > 1e-10)
        .collect();
    order.sort_by(|&a, &b| dmap[b as usize].total_cmp(&dmap[a as usize]));
    for &id in &order {
        let d = dmap[id as usize];
        let r = (d as f64).sqrt();
        let val = r as f32;
        let id = id as i64;
        let cz = id % nz;
        let cci = id / nz;
        let cy = cci / nx;
        let cx = cci % nx;
        let lz = radius_limit(r, pix[2]);
        for zz in -lz..=lz {
            let zf = zz as f64;
            let r_xy = (r * r - pix[2] * pix[2] * zf * zf).max(0.0).sqrt();
            let ly = radius_limit(r_xy, pix[1]);
            for yy in -ly..=ly {
                let yf = yy as f64;
                let r_x = (r_xy * r_xy - pix[1] * pix[1] * yf * yf).max(0.0).sqrt();
                let lx = radius_limit(r_x, pix[0]);
                for xx in -lx..=lx {
                    let ix = wrap(cx + xx, nx);
                    let iy = wrap(cy + yy, ny);
                    let iz = wrap(cz + zz, nz);
                    let ind = (iz + ix * nz + iy * nz * nx) as usize;
                    if !marked[ind] {
                        out[ind] = val;
                        marked[ind] = true;
                    }
                }
            }
        }
    }
    out
}

/// The C++ wraps once (a ball wider than the box indexes out of range there); `rem_euclid`
/// gives the same index wherever the C++ is defined.
fn wrap(i: i64, n: i64) -> i64 {
    i.rem_euclid(n)
}
