#!/usr/bin/env python3
"""Run the C++ golden harness over a parameter matrix and pack the dumps as .npz files.

Usage:
    python tools/golden/make_golden.py --harness BUILD/spire_golden --out tests/parity/golden [--full]

The default matrix is small (committed to the repository, a few MB). ``--full`` adds the larger
matrix from PORTING_PLAN.md §9.2, meant for CI artefacts, not for committing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS_LIMIT = 20_000  # store voxel positions only for small cases (they barely compress)

ARRAYS = {
    "points": ("points.f32", np.float32),
    "grid": ("grid.i16", np.int16),
    "channel": ("channel.i16", np.int16),
    "dist2": ("dist2.f32", np.float32),
    "projection": ("projection.f32", np.float32),
    "img_lin": ("img_lin.u8", np.uint8),
    "img_lin_inv": ("img_lin_inv.u8", np.uint8),
    "img_log": ("img_log.u8", np.uint8),
    "img_log_inv": ("img_log_inv.u8", np.uint8),
}
OPTIONAL_ARRAYS = {
    "network0": ("network0.i32", np.int32),
    "network1": ("network1.i32", np.int32),
    "network_channel": ("network_channel.i16", np.int16),
    "network_dist2": ("network_dist2.f32", np.float32),
    "mrct_dist2": ("mrct_dist2.f32", np.float32),
    "mrct": ("mrct.f32", np.float32),
}


def default_cases() -> list[dict]:
    """The committed matrix: every surface, several orientations, membranes and fill patterns."""
    cases: list[dict] = []
    base = dict(width=2, height=2, thickness=1, nx=32, nz=16)
    hkls = [(0, 0, 1), (1, 1, 0), (1, 1, 1), (2, 1, 1), (3, -2, 5), (-3, 0, 2), (0, 6, 4), (13, 7, 2)]
    for t in range(7):
        for hkl in hkls[:4] if t else hkls:
            cases.append(dict(base, type=t, h=hkl[0], k=hkl[1], l=hkl[2], mem="0,0.08"))
    # level extremes and vol_prop
    for lv in (-1.2, -0.3, 0.4, 1.3):
        cases.append(dict(base, type=0, h=1, k=1, l=1, level=lv, mem="0,0.08"))
    for vp in (0.0, 0.2, 0.5, 0.77, 1.0):
        cases.append(dict(base, type=2, h=0, k=0, l=1, vol_prop=vp, mem="0,0.08"))
    # odd/even/one resolutions and non-square slices
    for nx, nz in ((1, 1), (1, 5), (7, 3), (33, 17), (40, 1)):
        cases.append(dict(base, type=1, h=1, k=1, l=0, nx=nx, nz=nz, mem="0,0.08"))
    cases.append(dict(base, type=0, h=2, k=1, l=1, width=3, height=1.3, thickness=0.7, nx=45, nz=11, mem="0,0.08"))
    cases.append(dict(base, type=0, h=0, k=0, l=1, width=1, height=2.5, nx=20, nz=13, mem="0,0.08"))
    # positions
    for pos in (-0.37, 0.25, 1.9):
        cases.append(dict(base, type=0, h=1, k=1, l=1, position=pos, mem="0,0.08"))
    # membranes: several, +/- distances, overlapping / touching
    mems = ["0,0.02", "0,0.1,0.3,0.05", "0,0.1,-0.25,0.1", "0,0.06,0.2,0.04,-0.2,0.04,0.35,0.03",
            "0,0.1,0.1,0.1", "0,0.2,0.1,0.1"]
    for m in mems:
        cases.append(dict(base, type=0, h=2, k=1, l=1, mem=m))
    # every channel_filled pattern for 2 membranes (5 entries; odd entries are membranes)
    for bits in range(32):
        fill = ",".join(str((bits >> i) & 1) for i in range(5))
        cases.append(dict(base, type=1, h=1, k=1, l=1, nx=24, nz=12, mem="0,0.1,0.3,0.05", fill=fill))
    # unit-cell scaling, Lonsdaleite with uc_c
    cases.append(dict(base, type=0, h=1, k=1, l=1, uc_ab=1.7, mem="0,0.08"))
    cases.append(dict(base, type=3, h=0, k=0, l=1, uc_ab=1.0, uc_c=1.3, mem="0,0.08"))
    cases.append(dict(base, type=3, h=1, k=1, l=0, uc_ab=0.8, uc_c=1.1, mem="0,0.08"))
    # measurements (volumes, voxel areas, percolation)
    for t in (0, 1, 2):
        cases.append(dict(type=t, h=0, k=0, l=1, width=1, height=1, thickness=1, nx=24, nz=24,
                          mem="0,0.1,0.3,0.05", measure="vol,area,perc,perc_periodic"))
    meas = "vol,area,perc,perc_periodic"
    # merged channels (fills without a membrane in between), a filled first channel, tilted slices,
    # the other surfaces and non-cubic voxels
    cases.append(dict(type=0, nx=24, nz=24, width=1, height=1, thickness=1, mem="0,0.1,0.3,0.05",
                      fill="0,1,1,1,0", measure=meas))
    cases.append(dict(type=1, nx=24, nz=24, width=1, height=1, thickness=1, mem="0,0.08,0.25,0.04",
                      fill="1,1,0,1,0", measure=meas))
    cases.append(dict(type=2, h=1, k=1, l=0, width=1.5, height=1.0, thickness=0.6, nx=30, nz=12,
                      mem="0,0.06", measure=meas))
    cases.append(dict(type=3, nx=20, nz=20, width=1, height=1.732, thickness=1.7327, mem="0,0.05",
                      measure=meas))
    cases.append(dict(type=4, nx=24, nz=24, width=1, height=1, thickness=1, mem="0,0.05,-0.2,0.04",
                      measure=meas))
    cases.append(dict(type=5, nx=20, nz=20, width=1, height=1, thickness=1, mem="0,0.05", measure=meas))
    cases.append(dict(type=6, nx=20, nz=20, width=1, height=1, thickness=1, mem="0,0.05", measure=meas))
    cases.append(dict(type=0, h=1, k=1, l=1, width=1.2, height=0.8, thickness=0.5, nx=28, nz=10,
                      vol_prop=0.3, mem="0,0.04,0.15,0.03", measure=meas))
    # topological networks (homotopic thinning) and the max-radius-covering transform
    for t, extra in ((0, {}), (1, {}), (2, {"mem": "0,0.05,0.2,0.03"}), (3, {"height": 1.732, "thickness": 1.7327}),
                     (4, {}), (2, {"h": 1, "k": 1, "l": 1, "thickness": 0.5})):
        c = dict(type=t, nx=24, nz=24, width=1, height=1, thickness=1, mem="0,0.06", measure="network,mrct")
        c.update(extra)
        cases.append(c)
    return cases


def full_cases() -> list[dict]:
    out = []
    for c in default_cases():
        c = dict(c)
        c["nx"] = max(int(c.get("nx", 32)) * 4, 1)
        c["nz"] = max(int(c.get("nz", 16)) * 4, 1)
        out.append(c)
    return out


def case_name(i: int, c: dict) -> str:
    return f"case_{i:03d}"


def run_case(harness: Path, case: dict, workdir: Path) -> dict:
    args = [str(harness), "case", str(workdir)] + [f"{k}={v}" for k, v in case.items()]
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or f"exit {proc.returncode}"}
    scalars = {}
    for line in (workdir / "scalars.txt").read_text().splitlines():
        k, _, v = line.partition("=")
        vals = [float(x) for x in v.split(",")] if v else []
        scalars[k] = vals if ("," in v or k in VECTOR_KEYS) else vals[0]
    return {"scalars": scalars, "stderr": proc.stderr}


VECTOR_KEYS = {"b1", "b2", "uc_dim_in_orientation", "a", "inv_a", "L", "A_rec", "membranes", "channel_filled",
               "volumes", "surface_area", "perc_threshold", "max_pore_radius", "perc_threshold_periodic",
               "max_pore_radius_periodic", "min_channel_diameter"}


def kernel_table(harness: Path, out: Path) -> int:
    """IML kernelLong results for every hkl in -12..12 (cube) plus 5000 random triples up to +-500."""
    r = np.arange(-12, 13)
    cube = np.stack(np.meshgrid(r, r, r, indexing="ij"), axis=-1).reshape(-1, 3)
    cube = cube[np.any(cube != 0, axis=1)]
    rng = np.random.default_rng(20261204)
    rand = rng.integers(-500, 501, size=(5000, 3))
    rand = rand[np.any(rand != 0, axis=1)]
    hkl = np.concatenate([cube, rand])
    stdin = "".join(f"{h} {k} {l}\n" for h, k, l in hkl)
    proc = subprocess.run([str(harness), "kernel"], input=stdin, capture_output=True, text=True, check=True)
    vecs = np.array([[int(v) for v in line.split()] for line in proc.stdout.splitlines()], dtype=np.int64)
    np.savez_compressed(out / "kernels.npz", hkl=hkl.astype(np.int64), x=vecs[:, :3], y=vecs[:, 3:])
    return len(hkl)


def edt_table(harness: Path, out: Path) -> int:
    """Standalone EDT cases: random grids, periodic or not, anisotropic spacing (incl. > 1 and < 1)."""
    rng = np.random.default_rng(424242)
    arrays: dict[str, np.ndarray] = {}
    meta = []
    shapes = [(1, 1, 1), (1, 1, 7), (5, 1, 1), (2, 3, 4), (7, 6, 5), (9, 8, 1), (16, 16, 16), (13, 11, 17)]
    spacings = [(1.0, 1.0, 1.0), (0.05, 0.05, 0.05), (2.5, 0.7, 1.3), (0.013, 0.021, 0.0071), (3.0, 3.0, 3.0)]
    i = 0
    for shape in shapes:
        for spacing in spacings:
            for periodic in (False, True):
                for density in (0.0, 0.03, 0.4):
                    nx, ny, nz = shape
                    grid = (rng.random(nx * ny * nz) < density).astype(np.int16)
                    with tempfile.TemporaryDirectory() as td:
                        fin, fout = Path(td) / "in.i16", Path(td) / "out.f32"
                        grid.tofile(fin)
                        subprocess.run([str(harness), "edt", str(fin), str(fout), str(nx), str(ny), str(nz),
                                        *(repr(c) for c in spacing), str(int(periodic))], check=True)
                        arrays[f"grid_{i}"] = grid
                        arrays[f"dist2_{i}"] = np.fromfile(fout, dtype=np.float32)
                    meta.append([nx, ny, nz, *spacing, int(periodic)])
                    i += 1
    arrays["meta"] = np.array(meta, dtype=np.float64)
    np.savez_compressed(out / "edt.npz", **arrays)
    return i


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    cases = full_cases() if a.full else default_cases()
    a.out.mkdir(parents=True, exist_ok=True)
    index = []
    for i, case in enumerate(cases):
        name = case_name(i, case)
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            res = run_case(a.harness, case, wd)
            entry = {"name": name, "params": case}
            if "error" in res:
                entry["error"] = res["error"]
            else:
                entry["scalars"] = res["scalars"]
                if res["stderr"]:
                    entry["stderr"] = res["stderr"]
                arrays = {}
                for key, (fn, dt) in ARRAYS.items():
                    arr = np.fromfile(wd / fn, dtype=dt)
                    if key == "points" and arr.size // 3 > POINTS_LIMIT:
                        continue
                    arrays[key] = arr
                for key, (fn, dt) in OPTIONAL_ARRAYS.items():
                    if (wd / fn).exists():
                        arrays[key] = np.fromfile(wd / fn, dtype=dt)
                for f in sorted(wd.glob("txt_*.txt")):  # print_* exports, byte for byte
                    arrays[f.stem] = np.frombuffer(f.read_bytes(), dtype=np.uint8)
                arrays["params_txt"] = np.frombuffer((wd / "params.txt").read_bytes(), dtype=np.uint8)
                np.savez_compressed(a.out / f"{name}.npz", **arrays)
            index.append(entry)
    n_e = edt_table(a.harness, a.out)
    print(f"{n_e} EDT cases written to {a.out / 'edt.npz'}")
    n_k = kernel_table(a.harness, a.out)
    print(f"{n_k} IML kernels written to {a.out / 'kernels.npz'}")
    (a.out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    n_err = sum("error" in e for e in index)
    print(f"{len(index)} cases written to {a.out} ({n_err} rejected by the C++ setters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
