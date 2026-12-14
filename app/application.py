"""Application bootstrapper for SIX SEVEN."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

from PySide6.QtWidgets import QApplication

from app.config import AppConfig, DEFAULT_SETTINGS_PATH
from ui.main_window import MainWindow


def run_application() -> int:
    """Initialize Qt application, show MainWindow, and run event loop."""
    # Ensure Matplotlib (imported transitively by MediaPipe) uses a fast writable cache dir
    if "MPLCONFIGDIR" not in os.environ:
        mpl_cache = Path(tempfile.gettempdir()) / "six_seven_mpl_cache"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_cache)

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("SIX SEVEN")
    qt_app.setOrganizationName("SixSevenVision")

    config = AppConfig.load(DEFAULT_SETTINGS_PATH)
    window = MainWindow(config=config)
    window.show()
    return qt_app.exec()
