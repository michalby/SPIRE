//! `homotopic_thinning<short>` (homotopic_thinning.cpp), bit-faithful including the processing order.
//!
//! * Seeds: the exterior points (6-neighbour of a voxel with another |channel|), queued in the iteration
//!   order of the C++ `unordered_set` (emulated in `usetemu`).
//! * Queue: `std::multimap<float, int>` keyed by `(float) sqrt(d²)`; equal keys pop first-in first-out.
//! * `point_deletable(id, 26, 6)`: the 26 neighbours whose value equals the centre's form exactly one
//!   26-connected component, and the other 26 neighbours form exactly one 6-connected component that
//!   touches a 6-neighbour of the centre (the C++ passes m = 26 for both, so the background uses the full
//!   26-neighbourhood, not the 18 of Bertrand–Malandain).
//! * The skeleton is an `unordered_set` of every point found non-deletable, even if it is deleted later.
//!
//! Neighbourhood adjacency is computed once from voxel ids (periodic wrap), as the C++ does per call, so
//! grids 3 voxels wide get the same wrap-around adjacency. Grids with a dimension below 3 make the C++
//! loop past the end of a vector (undefined behaviour) and are rejected.

use crate::usetemu::USet;
use std::collections::{BTreeMap, HashMap};

/// (dx, dy, dz) of the 26 neighbours in the order of `iterable_voxel::get_26_neighbors`
/// (+x = r, +y = f, +z = u).
pub const OFFS26: [(i64, i64, i64); 26] = [
    (0, 0, 1),
    (0, 0, -1),
    (-1, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (-1, 1, 0),
    (1, 1, 0),
    (-1, -1, 0),
    (1, -1, 0),
    (-1, 0, 1),
    (-1, 0, -1),
    (1, 0, 1),
    (1, 0, -1),
    (0, 1, 1),
    (0, 1, -1),
    (0, -1, 1),
    (0, -1, -1),
    (-1, 1, 1),
    (1, 1, 1),
    (-1, -1, 1),
    (1, -1, 1),
    (-1, 1, -1),
    (1, 1, -1),
    (-1, -1, -1),
    (1, -1, -1),
];

pub struct Grid {
    pub nx: i64,
    pub ny: i64,
    pub nz: i64,
}

impl Grid {
    pub fn coords(&self, id: i64) -> (i64, i64, i64) {
        let z = id % self.nz;
        let c = id / self.nz;
        (c % self.nx, c / self.nx, z)
    }

    pub fn id(&self, x: i64, y: i64, z: i64) -> i64 {
        let x = x.rem_euclid(self.nx);
        let y = y.rem_euclid(self.ny);
        let z = z.rem_euclid(self.nz);
        z + x * self.nz + y * self.nz * self.nx
    }

    pub fn nbs(&self, id: i64, n: usize) -> impl Iterator<Item = i64> + '_ {
        let (x, y, z) = self.coords(id);
        OFFS26[..n]
            .iter()
            .map(move |&(dx, dy, dz)| self.id(x + dx, y + dy, z + dz))
    }
}

/// Adjacency between the 26 neighbourhood positions, by voxel id with periodic wrap.
struct Adjacency {
    adj26: [u32; 26],
    adj6: [u32; 26],
}

fn adjacency(g: &Grid) -> Adjacency {
    let c = g.id(1, 1, 1);
    let ids: Vec<i64> = g.nbs(c, 26).collect();
    let mut adj26 = [0u32; 26];
    let mut adj6 = [0u32; 26];
    for (i, &p) in ids.iter().enumerate() {
        for (n, adj) in [(26usize, &mut adj26), (6usize, &mut adj6)] {
            for q in g.nbs(p, n) {
                for (j, &pj) in ids.iter().enumerate() {
                    if pj == q {
                        adj[i] |= 1 << j;
                    }
                }
            }
        }
    }
    Adjacency { adj26, adj6 }
}

fn components(mask: u32, adj: &[u32; 26]) -> Vec<u32> {
    let mut left = mask;
    let mut out = Vec::new();
    while left != 0 {
        let start = left.trailing_zeros();
        let mut comp = 1u32 << start;
        let mut frontier = comp;
        while frontier != 0 {
            let i = frontier.trailing_zeros();
            frontier &= frontier - 1;
            let new = adj[i as usize] & mask & !comp;
            comp |= new;
            frontier |= new;
        }
        left &= !comp;
        out.push(comp);
    }
    out
}

fn deletable(same: u32, a: &Adjacency) -> bool {
    let all = (1u32 << 26) - 1;
    let img = components(same, &a.adj26).len();
    if img != 1 {
        return false;
    }
    let six = 0b11_1111u32;
    let bg = components(all & !same, &a.adj6)
        .into_iter()
        .filter(|c| c & six != 0)
        .count();
    bg == 1
}

/// `find_channel_skeleton(ch_id)` on `image` (modified in place, as the C++ member is). Returns the
/// skeleton in `unordered_set` iteration order.
pub fn find_channel_skeleton(
    image: &mut [i16],
    dmap: &[f32],
    dims: [usize; 3],
    ch_id: i16,
) -> Vec<u32> {
    let g = Grid {
        nx: dims[0] as i64,
        ny: dims[1] as i64,
        nz: dims[2] as i64,
    };
    let adj = adjacency(&g);
    let mut cache: HashMap<u32, bool> = HashMap::new();
    let ach = (ch_id as i32).abs();
    let size = image.len();

    // get_exterior_points(ch_id, 6)
    let mut ext = USet::new(size);
    for ii in 0..size {
        if (image[ii] as i32).abs() == ach
            && g.nbs(ii as i64, 6)
                .any(|q| (image[q as usize] as i32).abs() != ach)
        {
            ext.insert(ii as u32);
        }
    }

    let key = |i: usize| ((dmap[i] as f64).sqrt() as f32).to_bits(); // non-negative: bits sort like values
    let mut queued = vec![false; size];
    let mut queue: BTreeMap<(u32, u64), u32> = BTreeMap::new();
    let mut seq = 0u64;
    for it in ext.to_vec() {
        queue.insert((key(it as usize), seq), it);
        seq += 1;
        queued[it as usize] = true;
    }

    let mut graph = USet::new(size);
    let mut nb = [0i64; 26];
    while let Some((_, id)) = queue.pop_first() {
        let id = id as usize;
        queued[id] = false;
        for (k, q) in g.nbs(id as i64, 26).enumerate() {
            nb[k] = q;
        }
        let centre = image[id];
        let mut same = 0u32;
        for (k, &q) in nb.iter().enumerate() {
            if image[q as usize] == centre {
                same |= 1 << k;
            }
        }
        let del = *cache.entry(same).or_insert_with(|| deletable(same, &adj));
        if del {
            image[id] = 0;
            for &q in nb.iter() {
                let q = q as usize;
                if (image[q] as i32).abs() == ach && !queued[q] {
                    queue.insert((key(q), seq), q as u32);
                    seq += 1;
                    queued[q] = true;
                }
            }
        } else {
            graph.insert(id as u32);
        }
    }
    graph.to_vec()
}
