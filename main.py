"""Entry point for SIX SEVEN — AI Gesture & Voice Recognition System."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile


def _ensure_mpl_cache() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        mpl_cache = Path(tempfile.gettempdir()) / "six_seven_mpl_cache"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_cache)


def _check_dependencies() -> None:
    missing: list[str] = []
    for pkg in ("cv2", "mediapipe", "numpy", "PySide6"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(
            "Missing required dependencies: "
            + ", ".join(missing)
            + "\nInstall them with:\n  pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)


def main() -> int:
    _ensure_mpl_cache()
    _check_dependencies()
    from app.application import run_application

    return run_application()


if __name__ == "__main__":
    raise SystemExit(main())
