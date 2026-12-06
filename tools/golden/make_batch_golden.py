"""Runs the unchanged C++ batch tool (CMake target ``spire_batch_tool``) on fixed command lines and stores
its summaries, faulty lists and image digests in ``tests/parity/golden/batch/``.

Random mode seeds from ``time(NULL)``: a preloaded ``time()`` returns ``SEED`` (the Python port takes
``--seed``). No post-processing here (it reads the nanosecond clock; ``random.npz`` covers it).
Usage: ``python tools/golden/make_batch_golden.py --tool build/spire_batch_tool``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "ordered": (None, "--membranes 0,0.03,0.3,0.05 --filled_channels 0,1,0,1,0 --resolution 40,20 --fn_prefix c "
                      "--summary_format human --struct_types 0:2:1 --miller_h 0,1,2 --miller_k 0:1:1 --miller_l 1,2 "
                      "--slice_width 1.5 --slice_height 1"),
    "random": (1234567, "--membranes 0,0.03 --filled_channels 0,1,0 --resolution 32,16 --fn_prefix r --mode random "
                        "--N 12 --quadratic --skip struct_types,4 --struct_types 0,0,2.99 --slice_width 1,1,0.4 "
                        "--miller_h 0,-1,2 --miller_k 0,-1,2 --miller_l 1,1,1 --surface_level 0,-0.3,0.3"),
    "random_faulty": (99, "--membranes 0,0.03,-0.2,0.04 --filled_channels 1,0,0,1,0 --resolution 24,12 --fn_prefix q "
                          "--summary_format human --mode random --N 15 --miller_h 0,-0.6,0.6 --miller_k 0,-0.6,0.6 "
                          "--miller_l 0,-0.6,0.6 --slice_thickness 1,0.5,0.6 --membrane_width 1,0.05,0.01"),
}
FAKETIME = "#include <time.h>\n#include <stdlib.h>\ntime_t time(time_t *t) { time_t v = atol(getenv(\"FAKE_TIME\"));" \
           " if (t) *t = v; return v; }\n"


def digests(folder: Path) -> dict[str, str]:
    return {f.name: hashlib.sha256(np.ascontiguousarray(np.array(Image.open(f))).tobytes()).hexdigest()
            for f in sorted(folder.glob("*.png"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "tests/parity/golden/batch")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / "ft.c").write_text(FAKETIME)
        subprocess.run(["gcc", "-shared", "-fPIC", str(tmp / "ft.c"), "-o", str(tmp / "ft.so")], check=True)
        index = {}
        for name, (seed, cmd) in CASES.items():
            run = tmp / name
            run.mkdir()
            env = dict(os.environ)
            if seed is not None:
                env.update(FAKE_TIME=str(seed), LD_PRELOAD=str(tmp / "ft.so"))
            res = subprocess.run([str(args.tool.resolve()), *cmd.split()], cwd=run, env=env, capture_output=True,
                                 text=True, check=True)
            prefix = cmd.split("--fn_prefix ")[1].split()[0]
            files = {"summary": (run / f"{prefix}_summary.txt").read_text()}
            if (run / f"{prefix}_faulty.txt").exists():
                files["faulty"] = (run / f"{prefix}_faulty.txt").read_text()
            index[name] = {"seed": seed, "args": cmd, "prefix": prefix, "stdout": res.stdout, **files,
                           "images": digests(run)}
    (args.out / "batch.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"wrote {args.out / 'batch.json'}")


if __name__ == "__main__":
    main()
