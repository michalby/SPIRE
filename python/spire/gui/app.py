"""``spire-gui``: starts the SPIRE window."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spire-gui", description="SPIRE graphical interface")
    ap.add_argument("--config", default="global_settings.conf",
                    help="settings file (default: global_settings.conf in the current folder, as SPIRE)")
    ap.add_argument("--params", help="parameter file to open")
    args, qt_args = ap.parse_known_args(argv)
    from PySide6.QtWidgets import QApplication

    from ..config import GlobalSettings
    from .window import MainWindow

    app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
    w = MainWindow(GlobalSettings.load(args.config))
    if args.params:
        w.read_parameters(args.params)
    w.show()
    code = app.exec()
    w.shutdown()
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
