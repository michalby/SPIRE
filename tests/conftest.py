from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

GOLDEN = Path(__file__).parent / "parity" / "golden"
# keep the app's preferences (last folder, floating window) out of the user's own settings
os.environ.setdefault("SPIRE_SETTINGS_FILE", str(Path(tempfile.mkdtemp(prefix="spire-test-")) / "settings.ini"))


def golden_index() -> list[dict]:
    return json.loads((GOLDEN / "index.json").read_text())


def load_golden(name: str) -> dict[str, np.ndarray]:
    with np.load(GOLDEN / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="session")
def golden_cases() -> list[dict]:
    return [c for c in golden_index() if "error" not in c]
