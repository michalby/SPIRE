//! Port of `distance_transform<short, float>::compute_distance_map` (src/distance_transform.cpp).
//!
//! Bit-faithful: storage in f32, the intersection `s` and the envelope evaluation in f64 and
//! rounded to f32 on store, the non-squared sentinel `max(n)·max(px)·10`, the initial envelope
//! bounds `±(f32)p·FLT_MAX` (±inf for p > 1), and the periodic extension's int/round asymmetry.
use rayon::prelude::*;

/// `do_distance_transform` for one line.
pub fn edt_1d(grid: &[f32], periodic: bool, pixsize: f64) -> Vec<f32> {
    let n = grid.len();
    let grid_ext: Vec<f32> = if periodic {
        let mut g = vec![0f32; 2 * n];
        let half = 0.5 * n as f64;
        for (ii, &val) in grid.iter().enumerate() {
            g[(ii as f64 + half) as usize] = val;
        }
        let shift = (0.5 * n as f64).round() as usize; // C round: half away from zero (n >= 0)
        for ii in 0..((n as f64 * 0.5) as i64).max(0) as usize {
            g[ii] = grid[ii + shift];
        }
        let base = (0.5 * n as f64) as usize + n;
        let mut ii = 0usize;
        while (ii as f64) < n as f64 * 0.5 {
            g[ii + base] = grid[ii];
            ii += 1;
        }
        g
    } else {
        grid.to_vec()
    };
    let m = grid_ext.len();
    let p = pixsize;
    let pf = p as f32;
    let mut v: Vec<usize> = vec![0];
    let mut z: Vec<f32> = vec![-pf * f32::MAX, pf * f32::MAX];
    let mut k: usize = 0;

    let inter = |ii: usize, ii_l: f32, vk: usize, g: &[f32]| -> f32 {
        let a = g[ii] + ii_l * ii_l; // float
        let vk2 = ((vk as i32).wrapping_mul(vk as i32)) as f64; // int*int
        let b = g[vk] as f64 + vk2 * p * p; // double
        let num = a as f64 - b;
        let den = 2.0 * (ii_l as f64 - p * vk as f64);
        (num / den) as f32
    };

    for ii in 1..m {
        let ii_l = (ii as f64 * p) as f32;
        let mut s = inter(ii, ii_l, v[k], &grid_ext);
        while s <= z[k] {
            k = k.wrapping_sub(1);
            s = inter(ii, ii_l, v[k], &grid_ext);
        }
        k += 1;
        if k < v.len() {
            v[k] = ii;
        } else {
            v.push(ii);
        }
        if k < z.len() {
            z[k] = s;
        } else {
            z.push(s);
        }
        if k + 1 < z.len() {
            z[k + 1] = f32::MAX;
        } else {
            z.push(f32::MAX);
        }
    }

    let mut out = vec![0f32; m];
    let mut k: usize = 0;
    for (ii, o) in out.iter_mut().enumerate() {
        while (z[k + 1] as f64) < ii as f64 * p {
            k += 1;
        }
        let d = (ii as u32).wrapping_sub(v[k] as u32);
        let sq = d.wrapping_mul(d) as f64;
        *o = (p * p * sq + grid_ext[v[k]] as f64) as f32;
    }
    if periodic {
        let off = (n as f64 * 0.5) as usize;
        out[off..off + n].to_vec()
    } else {
        out
    }
}

/// 3-D squared EDT of `img` (index `z + x*nz + y*nz*nx`), passes z -> y -> x as in C++.
pub fn edt_3d(img: &[i16], dims: [usize; 3], px: [f64; 3], periodic: bool) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    assert_eq!(img.len(), total);
    let maxn = nx.max(ny).max(nz) as u32 as f64;
    let maxp = px[0].max(px[1]).max(px[2]);
    let max = (maxn * maxp * 10.0) as f32;

    // stacks (z), contiguous
    let mut map_stacks = vec![0f32; total];
    map_stacks
        .par_chunks_mut(nz.max(1))
        .enumerate()
        .for_each(|(ii, out)| {
            let stack: Vec<f32> = (0..nz)
                .map(|jj| if img[jj + ii * nz] == 0 { max } else { 0.0 })
                .collect();
            out.copy_from_slice(&edt_1d(&stack, periodic, px[2]));
        });
    // columns (y): ii = z + x*nz, element jj at ii + jj*nz*nx -> map_cols[ii*ny + jj]
    let mut map_cols = vec![0f32; total];
    map_cols
        .par_chunks_mut(ny.max(1))
        .enumerate()
        .for_each(|(ii, out)| {
            let col: Vec<f32> = (0..ny).map(|jj| map_stacks[ii + jj * nz * nx]).collect();
            out.copy_from_slice(&edt_1d(&col, periodic, px[1]));
        });
    // rows (x): ii = z*ny + y, element jj at ii + jj*ny*nz -> map_unsorted[ii*nx + jj]
    let mut map_unsorted = vec![0f32; total];
    map_unsorted
        .par_chunks_mut(nx.max(1))
        .enumerate()
        .for_each(|(ii, out)| {
            let row: Vec<f32> = (0..nx).map(|jj| map_cols[ii + jj * ny * nz]).collect();
            out.copy_from_slice(&edt_1d(&row, periodic, px[0]));
        });
    // back to z + x*nz + y*nz*nx
    let mut map = vec![0f32; total];
    map.par_chunks_mut(nz.max(1))
        .enumerate()
        .for_each(|(ii, out)| {
            for (jj, o) in out.iter_mut().enumerate() {
                *o = map_unsorted[ii + jj * nx * ny];
            }
        });
    map
}
