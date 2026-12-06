"""``spire-gui``: starts the SPIRE window."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_CONFIG = "global_settings.conf"


def config_path(arg: str) -> str:
    """The settings file: as given, else (in a PyInstaller bundle, started from anywhere) the bundled copy."""
    bundled = Path(getattr(sys, "_MEIPASS", "")) / DEFAULT_CONFIG
    if arg == DEFAULT_CONFIG and not Path(arg).exists() and getattr(sys, "frozen", False) and bundled.exists():
        return str(bundled)
    return arg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spire-gui", description="SPIRE graphical interface")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help="settings file (default: global_settings.conf in the current folder, as SPIRE)")
    ap.add_argument("--params", help="parameter file to open")
    args, qt_args = ap.parse_known_args(argv)
    from PySide6.QtWidgets import QApplication

    from ..config import GlobalSettings
    from .window import MainWindow

    app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
    QApplication.setApplicationName("SPIRE")  # the macOS app menu, settings and dialogs use it
    QApplication.setApplicationDisplayName("SPIRE")
    QApplication.setOrganizationName("SPIRE")
    w = MainWindow(GlobalSettings.load(config_path(args.config)))
    if args.params:
        w.read_parameters(args.params)
    w.show()
    code = app.exec()
    w.shutdown()
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
