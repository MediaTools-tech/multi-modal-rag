from __future__ import annotations

import logging
import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from multimodal_rag.config import Settings

logger = logging.getLogger(__name__)


def _load_startup_settings() -> tuple[Settings, Exception | None]:
    """Load settings for GUI startup, falling back to safe defaults on error.

    Invalid .env values are a configuration issue the user can fix from the
    Settings dialog, not a reason for the window to fail to open. CLI entry
    points still use strict get_settings(); the GUI surfaces the error in chat.
    """
    from pydantic import ValidationError

    from multimodal_rag.config import Settings, get_settings

    try:
        return get_settings(), None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Invalid settings at GUI startup: %s", exc)
        if isinstance(exc, ValidationError) and any(
            "POSTGRES_PASSWORD is empty" in str(detail.get("msg", ""))
            for detail in exc.errors()
        ):
            # Preserve the rest of .env (notably ACTIVE_DB_ENGINE=POSTGRES) so
            # the Settings dialog shows the real selected engine while the
            # password field stays blank for the user to fill in.
            try:
                settings = Settings(POSTGRES_PASSWORD="__mrag_missing_password__")
                return settings.model_copy(update={"POSTGRES_PASSWORD": ""}), exc
            except Exception:  # noqa: BLE001
                pass
        try:
            return Settings(_env_file=None), exc
        except Exception:  # noqa: BLE001
            return Settings.model_construct(), exc


def _has_display() -> bool:
    if os.environ.get("QT_QPA_PLATFORM"):
        return True
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _quiet_third_party_loggers() -> None:
    """Keep harmless HF/cross-encoder probe logs out of the console."""
    noisy = ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "transformers")
    for name in noisy:
        logging.getLogger(name).setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    _quiet_third_party_loggers()
    try:
        from PySide6.QtWidgets import QApplication
    except Exception:
        print(
            'PySide6 is not installed. Install the GUI extra: pip install -e ".[gui]"',
            file=sys.stderr,
        )
        return 1

    if not _has_display():
        print(
            "No display detected. mrag-gui needs a desktop session (X11/Wayland).\n"
            "On a headless server use the CLI instead: `mrag-ingest` / `mrag-query`.",
            file=sys.stderr,
        )
        return 2

    from PySide6.QtCore import QTimer

    from multimodal_rag.gui.main_window import MainWindow
    from multimodal_rag.gui.theme import app_qss, get_palette

    # Frozen first-run seeding + MRAG_HOME anchoring already ran in the
    # PyInstaller runtime hook (mrag_runtime_hook.py), before config import.
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Multi-Engine Hybrid RAG")
    settings, settings_error = _load_startup_settings()
    app.setStyleSheet(app_qss(get_palette(settings.GUI_THEME.value)))
    window = MainWindow(settings=settings, startup_error=settings_error)
    window.show()
    # After the window is up, offer to fetch ffmpeg if it is missing. Skip the
    # prompt while settings are invalid so the chat error is not buried.
    if settings_error is None:
        QTimer.singleShot(600, window.ensure_ffmpeg)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
