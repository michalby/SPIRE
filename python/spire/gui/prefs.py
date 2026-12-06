"""The app's stored preferences (last folder, floating window). ``SPIRE_SETTINGS_FILE`` redirects them to an
INI file, so tests and scripted runs leave the user's preferences alone."""
from __future__ import annotations

import os

from PySide6.QtCore import QSettings


def settings() -> QSettings:
    path = os.environ.get("SPIRE_SETTINGS_FILE")
    if path:
        return QSettings(path, QSettings.Format.IniFormat)
    return QSettings("SPIRE", "SPIRE")
