"""``spire`` command-line entry point (PORTING_PLAN.md §8)."""
from __future__ import annotations

import argparse

from .. import __version__


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spire", description="SPIRE projections of triply periodic minimal surfaces")
    ap.add_argument("--version", action="version", version=f"spire {__version__}")
    ap.parse_args(argv)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
