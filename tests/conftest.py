from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).parent / "parity" / "golden"


def golden_index() -> list[dict]:
    return json.loads((GOLDEN / "index.json").read_text())


def load_golden(name: str) -> dict[str, np.ndarray]:
    with np.load(GOLDEN / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="session")
def golden_cases() -> list[dict]:
    return [c for c in golden_index() if "error" not in c]
