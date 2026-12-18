"""Application bootstrapper for Signora."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PySide6.QtWidgets import QApplication

from app.config import AppConfig, DEFAULT_SETTINGS_PATH
from ui.main_window import MainWindow


def _has_macos_gui_session() -> tuple[bool, str]:
    """Check whether this macOS process has an active Aqua WindowServer / IOSurface session."""
    if sys.platform != "darwin":
        return True, "non-darwin"
    qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if qpa in ("offscreen", "minimal"):
        return True, qpa
    try:
        proc = subprocess.run(
            ["launchctl", "managername"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        mgr = proc.stdout.strip()
        if proc.returncode == 0 and mgr == "Aqua":
            return True, "Aqua"
        detail = proc.stderr.strip() or mgr or f"exit {proc.returncode}"
        return False, detail
    except Exception as exc:
        return False, str(exc)


def run_application() -> int:
    """Initialize Qt application, show MainWindow, and run event loop."""
    # Ensure Matplotlib (imported transitively by MediaPipe) uses a fast writable cache dir
    if "MPLCONFIGDIR" not in os.environ:
        mpl_cache = Path(tempfile.gettempdir()) / "signora_mpl_cache"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_cache)

    ok_gui, session_detail = _has_macos_gui_session()
    if not ok_gui:
        print(
            "Unable to start Signora desktop window: macOS WindowServer / IOSurface access "
            f"is restricted in this shell ({session_detail}).\n"
            "Launch directly in macOS Terminal:\n"
            "  .venv/bin/python main.py\n"
            "Or run headless diagnostics with:\n"
            "  QT_QPA_PLATFORM=offscreen .venv/bin/python main.py",
            file=sys.stderr,
        )
        return 1

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("Signora")
    qt_app.setApplicationDisplayName("Signora")
    qt_app.setOrganizationName("Signora")

    config = AppConfig.load(DEFAULT_SETTINGS_PATH)
    window = MainWindow(config=config)
    window.show()
    return qt_app.exec()
