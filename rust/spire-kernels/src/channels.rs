//! Channels, membranes, colouring and the projection sum in one pass over the voxels.
//!
//! Fuses `assign_channels`, `mark_membranes`, `apply_channel_colors` and `project_grid` of
//! `spire.engines.exact.pipeline` (the second half of `set_grid` and the colouring loop of
//! `compute_projection` in src/surface_projection.cpp). Every comparison uses the same f64 values as
//! the NumPy versions (`sign as f64 * sqrt(d as f64)`), so the results are bit-identical, but no
//! f64 temporaries the size of the grid are allocated.
use rayon::prelude::*;

/// Sorted interval boundaries `d ± w/2` plus `±f64::MAX` (`mem_pos`).
pub fn membrane_positions(membranes: &[f64]) -> Vec<f64> {
    let mut pos = Vec::with_capacity(membranes.len() + 2);
    for pair in membranes.as_chunks::<2>().0 {
        pos.push(pair[0] + pair[1] / 2.0);
        pos.push(pair[0] - pair[1] / 2.0);
    }
    pos.push(-f64::MAX);
    pos.push(f64::MAX);
    pos.sort_by(|a, b| a.partial_cmp(b).unwrap());
    pos
}

#[inline]
fn channel_of(val: f64, pos: &[f64]) -> usize {
    let last = pos.len() - 1;
    if !(val >= pos[0] && val < pos[last]) {
        return last;
    }
    // first id with pos[id] <= val < pos[id + 1]; equals searchsorted(side="right") - 1
    pos.partition_point(|&p| p <= val) - 1
}

/// Returns `(grid, channel, projection)`; `projection` is `(ny, nx)` row-major, as `project_grid`.
/// Layout of the 3-D arrays: `z + x*nz + y*nz*nx`.
pub fn compose(
    grid: &[i16],
    sign: &[i16],
    dmap: &[f32],
    membranes: &[f64],
    filled: &[i32],
    dims: [usize; 3],
) -> (Vec<i16>, Vec<i16>, Vec<f32>) {
    let [nx, ny, nz] = dims;
    let pos = membrane_positions(membranes);
    let main_half = 0.5 * membranes[1];
    let secondary: Vec<(f64, f64)> = membranes[2..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0], p[1]))
        .collect();
    let col = nz.max(1);
    let mut out_grid = vec![0i16; grid.len()];
    let mut out_channel = vec![0i16; grid.len()];
    let mut proj = vec![0f32; nx * ny];
    out_grid
        .par_chunks_mut(col)
        .zip(out_channel.par_chunks_mut(col))
        .zip(proj.par_iter_mut())
        .enumerate()
        .for_each(|(c, ((g_out, ch_out), pr))| {
            let base = c * col;
            let mut count = 0u32;
            for z in 0..nz {
                let i = base + z;
                let s = sign[i];
                let real = (dmap[i] as f64).sqrt();
                let id = channel_of(s as f64 * real, &pos);
                let ch = ((id as i64 + 1) * s as i64) as i16;
                let mut g = grid[i];
                let mut mark = real < main_half;
                for &(d, w) in &secondary {
                    if d >= 0.0 {
                        mark |= real > (d - w / 2.0) && real < (d + w / 2.0) && ch > 0;
                    } else {
                        mark |= real > (-d - w / 2.0) && real < (-d + w / 2.0) && ch < 0;
                    }
                }
                if mark {
                    g = 1;
                }
                let k = (ch as i32).unsigned_abs() as usize;
                if k >= 1 && k <= filled.len() {
                    let ii = k - 1;
                    if ii.is_multiple_of(2) {
                        if filled[ii] != 0 {
                            g = 1;
                        }
                    } else if filled[ii] != 1 {
                        g = 0;
                    }
                }
                g_out[z] = g;
                ch_out[z] = ch;
                if g == 1 {
                    count += 1;
                }
            }
            *pr = count as f32;
        });
    // `grid` is laid out (y, x, z), so column c = x + y*nx is projection[y, x]
    (out_grid, out_channel, proj)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_matches_searchsorted() {
        let pos = membrane_positions(&[0.0, 0.1, 0.2, 0.05]);
        assert_eq!(pos.len(), 6);
        assert_eq!(channel_of(-1.0, &pos), 0);
        assert_eq!(channel_of(-0.05, &pos), 1);
        assert_eq!(channel_of(0.0, &pos), 1);
        assert_eq!(channel_of(0.05, &pos), 2);
        assert_eq!(channel_of(0.2, &pos), 3);
        assert_eq!(channel_of(f64::INFINITY, &pos), 5);
    }
}
