"""Iteration order of libstdc++'s ``std::unordered_set<int>`` (reference twin of ``usetemu.rs``).

Identity hash, bucket = value % bucket_count; a node goes to the front of its bucket, or to the front of
the whole list if its bucket is empty; a rehash walks the old list and rebuilds it the same way
(``_M_insert_bucket_begin`` / ``_M_rehash_aux``). Bucket counts follow ``_Prime_rehash_policy`` with max
load factor 1, starting from one bucket: inserting into a set that holds as many elements as it has
buckets grows it to the next count in ``BUCKETS`` (``tools/codegen/unordered_set_probe.cpp`` prints them).
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

BUCKETS = [1, 13, 29, 59, 127, 257, 541, 1109, 2357, 5087, 10273, 20753, 42043, 85229, 172933, 351061, 712697,
           1447153, 2938679, 5967347, 12117689, 24607243, 49969847, 101473717, 206062531, 418451333, 849749479,
           1725587117, 3504151727, 8589934583]
_BB = -1  # _M_before_begin


class UnorderedSet:
    def __init__(self, values: Iterable[int] = ()) -> None:
        self._nb_i = 0
        self._nxt: dict[int, int | None] = {}
        self._head: int | None = None
        self._buckets: dict[int, int] = {}
        for v in values:
            self.insert(v)

    @property
    def bucket_count(self) -> int:
        return BUCKETS[self._nb_i]

    def __len__(self) -> int:
        return len(self._nxt)

    def __contains__(self, v: object) -> bool:
        return v in self._nxt

    def _next(self, node: int) -> int | None:
        return self._head if node == _BB else self._nxt[node]

    def _set_next(self, node: int, v: int | None) -> None:
        if node == _BB:
            self._head = v
        else:
            self._nxt[node] = v

    def insert(self, v: int) -> None:
        if v in self._nxt:
            return
        if len(self._nxt) == (self.bucket_count if self._nb_i else 0):
            self._nb_i += 1
            self._rehash()
        nb = self.bucket_count
        b = v % nb
        if b in self._buckets:
            prev = self._buckets[b]
            self._nxt[v] = self._next(prev)
            self._set_next(prev, v)
        else:
            self._nxt[v] = self._head
            self._head = v
            after = self._nxt[v]
            if after is not None:
                self._buckets[after % nb] = v
            self._buckets[b] = _BB

    def _rehash(self) -> None:
        nb = self.bucket_count
        p = self._head
        self._head = None
        new: dict[int, int] = {}
        bbegin = 0
        while p is not None:
            nxt = self._nxt[p]
            b = p % nb
            if b not in new:
                self._nxt[p] = self._head
                self._head = p
                new[b] = _BB
                if self._nxt[p] is not None:
                    new[bbegin] = p
                bbegin = b
            else:
                prev = new[b]
                self._nxt[p] = self._next(prev)
                self._set_next(prev, p)
            p = nxt
        self._buckets = new

    def __iter__(self) -> Iterator[int]:
        p = self._head
        while p is not None:
            yield p
            p = self._nxt[p]
