//! Iteration order of libstdc++'s `std::unordered_set<int>` (identity hash, prime rehash policy).
//!
//! SPIRE's thinning seeds its queue by iterating an `unordered_set<int>` and returns its skeleton as one,
//! so reproducing that order makes the skeletons (and the exported network files) bit-identical.
//! The model follows `_Hashtable::_M_insert_bucket_begin` and `_M_rehash_aux` (unique keys); the bucket
//! counts are what `_Prime_rehash_policy` (max load factor 1) produces, starting from one bucket: an
//! insertion into a set holding as many elements as it has buckets grows it to the next count below.
//! `tools/codegen/check_unordered_set.py` checks the model against the real container.

pub const BUCKETS: [u64; 30] = [
    1, 13, 29, 59, 127, 257, 541, 1109, 2357, 5087, 10273, 20753, 42043, 85229, 172933, 351061,
    712697, 1447153, 2938679, 5967347, 12117689, 24607243, 49969847, 101473717, 206062531,
    418451333, 849749479, 1725587117, 3504151727, 8589934583,
];

const NONE: u32 = u32::MAX;
const EMPTY: i64 = -2;
const BEFORE_BEGIN: i64 = -1;

/// Set of non-negative ints below `domain`, iterated in libstdc++ order.
pub struct USet {
    nxt: Vec<u32>,
    present: Vec<bool>,
    head: u32,
    buckets: Vec<i64>, // EMPTY, BEFORE_BEGIN or the value of the node before the bucket's first node
    nb_i: usize,
    n: usize,
}

impl USet {
    pub fn new(domain: usize) -> Self {
        USet {
            nxt: vec![NONE; domain],
            present: vec![false; domain],
            head: NONE,
            buckets: vec![EMPTY; 1],
            nb_i: 0,
            n: 0,
        }
    }

    fn nb(&self) -> u64 {
        BUCKETS[self.nb_i]
    }

    fn bkt(&self, v: u32) -> usize {
        (v as u64 % self.nb()) as usize
    }

    fn next_of(&self, node: i64) -> u32 {
        if node == BEFORE_BEGIN {
            self.head
        } else {
            self.nxt[node as usize]
        }
    }

    fn set_next(&mut self, node: i64, v: u32) {
        if node == BEFORE_BEGIN {
            self.head = v;
        } else {
            self.nxt[node as usize] = v;
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn insert(&mut self, v: u32) {
        if self.present[v as usize] {
            return;
        }
        let limit = if self.nb_i == 0 {
            0
        } else {
            self.nb() as usize
        };
        if self.n == limit {
            self.nb_i += 1;
            self.rehash();
        }
        let b = self.bkt(v);
        let prev = self.buckets[b];
        if prev != EMPTY {
            let after = self.next_of(prev);
            self.nxt[v as usize] = after;
            self.set_next(prev, v);
        } else {
            self.nxt[v as usize] = self.head;
            self.head = v;
            let after = self.nxt[v as usize];
            if after != NONE {
                let ab = self.bkt(after);
                self.buckets[ab] = v as i64;
            }
            self.buckets[b] = BEFORE_BEGIN;
        }
        self.present[v as usize] = true;
        self.n += 1;
    }

    fn rehash(&mut self) {
        let nb = self.nb() as usize;
        let mut newb = vec![EMPTY; nb];
        let mut p = self.head;
        self.head = NONE;
        let mut bbegin = 0usize;
        while p != NONE {
            let next = self.nxt[p as usize];
            let b = (p as u64 % nb as u64) as usize;
            if newb[b] == EMPTY {
                self.nxt[p as usize] = self.head;
                self.head = p;
                newb[b] = BEFORE_BEGIN;
                if self.nxt[p as usize] != NONE {
                    newb[bbegin] = p as i64;
                }
                bbegin = b;
            } else {
                let prev = newb[b];
                let after = if prev == BEFORE_BEGIN {
                    self.head
                } else {
                    self.nxt[prev as usize]
                };
                self.nxt[p as usize] = after;
                if prev == BEFORE_BEGIN {
                    self.head = p;
                } else {
                    self.nxt[prev as usize] = p;
                }
            }
            p = next;
        }
        self.buckets = newb;
    }

    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.n);
        let mut p = self.head;
        while p != NONE {
            out.push(p);
            p = self.nxt[p as usize];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_order() {
        // 0..20 inserted ascending: 13 buckets until the 14th insertion, then 29.
        let mut s = USet::new(64);
        for v in 0..20 {
            s.insert(v);
        }
        assert_eq!(s.len(), 20);
        let mut sorted = s.to_vec();
        sorted.sort();
        assert_eq!(sorted, (0..20).collect::<Vec<_>>());
    }
}
