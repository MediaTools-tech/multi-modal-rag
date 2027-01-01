from __future__ import annotations

import os
import unittest
from unittest import mock

import pydantic


class GuiStartupSettingsTests(unittest.TestCase):
    def test_invalid_settings_fall_back_while_preserving_error(self) -> None:
        from multimodal_rag.gui.app import _load_startup_settings

        error = ValueError("invalid .env")
        with (
            mock.patch("multimodal_rag.config.get_settings", side_effect=error),
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            settings, startup_error = _load_startup_settings()

        self.assertIs(startup_error, error)
        self.assertEqual(settings.ACTIVE_DB_ENGINE.value, "LANCEDB")

    def test_settings_error_hides_pydantic_diagnostics(self) -> None:
        from multimodal_rag.config import Settings
        from multimodal_rag.gui.settings_errors import format_settings_error

        with self.assertRaises(pydantic.ValidationError) as ctx:
            Settings(
                _env_file=None,
                ACTIVE_DB_ENGINE="POSTGRES",
                POSTGRES_PASSWORD="",
                POSTGRES_URL="",
            )

        message = format_settings_error(ctx.exception)
        self.assertIn("Postgres is selected, but POSTGRES_PASSWORD is empty.", message)
        self.assertNotIn("errors.pydantic.dev", message)
        self.assertNotIn("input_value", message)
        self.assertNotIn("1 validation error for Settings", message)


if __name__ == "__main__":
    unittest.main()
