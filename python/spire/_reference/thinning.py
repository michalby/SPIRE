"""Literal pure-Python ``homotopic_thinning<short>`` (reference twin of ``thinning.rs``; slow, for tests)."""
from __future__ import annotations

import bisect
import math

import numpy as np

from .unordered_set import UnorderedSet

# get_26_neighbors order as (dx, dy, dz); +x = r, +y = f, +z = u
OFFS26 = [(0, 0, 1), (0, 0, -1), (-1, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0),
          (-1, 1, 0), (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 0, 1), (-1, 0, -1), (1, 0, 1), (1, 0, -1),
          (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
          (-1, 1, 1), (1, 1, 1), (-1, -1, 1), (1, -1, 1), (-1, 1, -1), (1, 1, -1), (-1, -1, -1), (1, -1, -1)]


class _Thinning:
    def __init__(self, image: np.ndarray, dmap: np.ndarray, dims: tuple[int, int, int]) -> None:
        self.nx, self.ny, self.nz = dims
        self.image = [int(v) for v in image]
        self.dmap = np.asarray(dmap, dtype=np.float32)

    def nbs(self, id_: int, n: int) -> list[int]:
        nz, nx = self.nz, self.nx
        z = id_ % nz
        c = id_ // nz
        x, y = c % nx, c // nx
        return [(z + dz) % nz + ((x + dx) % nx) * nz + ((y + dy) % self.ny) * nz * nx for dx, dy, dz in OFFS26[:n]]

    def exterior_points(self, ch: int) -> UnorderedSet:
        out = UnorderedSet()
        for ii, v in enumerate(self.image):
            if abs(v) == abs(ch) and any(abs(self.image[q]) != abs(ch) for q in self.nbs(ii, 6)):
                out.insert(ii)
        return out

    def components(self, center: int, img: bool) -> list[set[int]]:
        c = self.image[center]
        nbs = [q for q in self.nbs(center, 26) if (self.image[q] == c) == img]
        visited: set[int] = set()
        comps: list[set[int]] = []
        while len(visited) < len(nbs):
            start = next(q for q in nbs if q not in visited)
            comp = {start}
            to_visit = {start}
            while to_visit:
                p = to_visit.pop()
                visited.add(p)
                for el in (q for q in nbs if q in self.nbs(p, 26 if img else 6)):
                    comp.add(el)
                    if el not in visited:
                        to_visit.add(el)
            comps.append(comp)
        return comps

    def deletable(self, id_: int) -> bool:
        n26, n6 = set(self.nbs(id_, 26)), set(self.nbs(id_, 6))
        img = sum(1 for comp in self.components(id_, True) if comp & n26)
        bg = sum(1 for comp in self.components(id_, False) if comp & n6)
        return img == 1 and bg == 1

    def skeleton(self, ch: int) -> list[int]:
        def key(i: int) -> float:
            return float(np.float32(math.sqrt(float(self.dmap[i]))))

        queue: list[tuple[float, int, int]] = []  # (key, seq, id): sorted, FIFO among equal keys
        seq = 0
        queued = [False] * len(self.image)
        for it in self.exterior_points(ch):
            queue.append((key(it), seq, it))
            seq += 1
            queued[it] = True
        queue.sort()
        graph = UnorderedSet()
        while queue:
            _, _, id_ = queue.pop(0)
            queued[id_] = False
            if self.deletable(id_):
                self.image[id_] = 0
                for q in self.nbs(id_, 26):
                    if abs(self.image[q]) == abs(ch) and not queued[q]:
                        bisect.insort(queue, (key(q), seq, q))
                        seq += 1
                        queued[q] = True
            else:
                graph.insert(id_)
        return list(graph)


def channel_skeletons(image: np.ndarray, dmap: np.ndarray, dims: tuple[int, int, int], ch_ids: list[int]
                      ) -> list[np.ndarray]:
    if min(dims) < 3:
        raise ValueError("homotopic thinning needs at least 3 voxels along every axis (SPIRE is undefined below)")
    t = _Thinning(image, dmap, dims)
    return [np.array(t.skeleton(c), dtype=np.uint32) for c in ch_ids]
