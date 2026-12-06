"""Builds the random-number and image post-processing probes and writes ``tests/parity/golden/random.npz``.

Needs g++. The probes use the unchanged ``src/img_manip.cpp``; only the clock seed in a temporary copy is
replaced by a fixed one. Usage: ``python tools/golden/make_random_golden.py [--out DIR]``.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RNG_SEEDS = [0, 1, 5489, 123456789, 2**40 + 17]
IMG_CASES = [(1, 37, 23), (12345, 64, 48), (2**40 + 3, 16, 16), (7, 5, 9)]
CLOCK = "std::chrono::system_clock::now().time_since_epoch().count()"


def _build(tmp: Path) -> tuple[Path, Path]:
    src = (ROOT / "src/img_manip.cpp").read_text()
    assert src.count(CLOCK) == 3
    (tmp / "img_manip_seeded.cpp").write_text(src.replace(CLOCK, "spire_probe_seed"))
    rng, img = tmp / "random_probe", tmp / "imaging_probe"
    subprocess.run(["g++", "-O2", "-std=c++17", str(ROOT / "tools/codegen/random_probe.cpp"), "-o", str(rng)],
                   check=True)
    subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(ROOT / "src"), "-I", str(tmp),
                    str(ROOT / "tools/codegen/imaging_probe.cpp"), "-o", str(img)], check=True)
    return rng, img


def probe_image(w: int, h: int) -> np.ndarray:
    """A fixed input with flat regions (so rescaling and clipping matter) and noise."""
    img = np.random.default_rng(3).integers(0, 256, (h, w), dtype=np.uint8)
    img[:, : w // 3] = 0
    img[h // 2:, w // 2:] = 255
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "tests/parity/golden")
    args = ap.parse_args()
    data: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as t:
        rng, img = _build(Path(t))
        for s in RNG_SEEDS:
            out = subprocess.run([str(rng), str(s)], capture_output=True, text=True, check=True).stdout
            for kind in ("raw", "can", "uni", "nor", "int"):
                vals = [ln.split()[1] for ln in out.splitlines() if ln.startswith(kind + " ")]
                dtype = np.float64 if kind in ("can", "uni", "nor") else np.int64
                data[f"rng_{s}_{kind}"] = np.array(vals, dtype=dtype)
        for s, w, h in IMG_CASES:
            src = probe_image(w, h)
            out = subprocess.run([str(img), str(s), str(w), str(h)], input=src.tobytes(), capture_output=True,
                                 check=True).stdout.decode()
            for ln in out.splitlines():
                name, *vals = ln.split()
                data[f"img_{s}_{name}"] = np.array(vals, dtype=np.uint8).reshape(h, w)
    np.savez_compressed(args.out / "random.npz", **data)
    print(f"wrote {args.out / 'random.npz'} ({len(data)} arrays)")


if __name__ == "__main__":
    main()
