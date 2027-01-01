"""Build the desktop GUI and seed its distribution config.

    python packaging/pyinstaller/build_gui.py

Runs PyInstaller (mrag-gui.spec) then refreshes `.env.example` next to the
executable and seeds `.env` from it only if missing (never overwrites live
keys), so the distribution never contains real secrets. The recipient configures
via the GUI (Settings) or by editing the seeded `.env` directly.

PyInstaller does not cross-compile: run this on the target OS (Windows for the
`.exe`, Linux for the Linux binary).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IS_WINDOWS = sys.platform.startswith("win")
EXECUTABLE_NAME = "MultiModalRAG.exe" if IS_WINDOWS else "MultiModalRAG"
FFMPEG_NAME = "ffmpeg.exe" if IS_WINDOWS else "ffmpeg"


def main() -> int:
    if shutil.which("pyinstaller") is None:
        print(
            "pyinstaller not found. Install the build extra first: "
            'pip install -e ".[gui,build]"  (or: pip install pyinstaller)',
            file=sys.stderr,
        )
        return 1

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(ROOT / "dist"),
            "--workpath",
            str(ROOT / "build"),
            str(HERE / "mrag-gui.spec"),
        ],
        cwd=str(ROOT),
    )
    if result.returncode != 0:
        return result.returncode

    dist = ROOT / "dist" / "MultiModalRAG"
    example = ROOT / ".env.example"
    if not dist.is_dir() or not example.is_file():
        print(f"Expected {dist} and {example} to exist after the build.", file=sys.stderr)
        return 1

    executable = dist / EXECUTABLE_NAME
    if not executable.is_file():
        print(f"Expected build output {executable} to exist after the build.", file=sys.stderr)
        return 1

    shutil.copyfile(example, dist / ".env.example")
    if not (dist / ".env").is_file():
        shutil.copyfile(example, dist / ".env")
        print(f"\nSeeded blank config: {dist / '.env'} (+ .env.example)")
    else:
        print(f"\nKept existing config: {dist / '.env'} (refreshed .env.example)")
    print(
        f"Recipient: run {EXECUTABLE_NAME}, set providers/keys in Settings "
        "(or edit .env), then restart. Keep .env next to the executable and "
        "launch from that folder."
    )
    if shutil.which("ffmpeg") is None and not (dist / FFMPEG_NAME).is_file():
        print(
            "\nNOTE: no ffmpeg found — video files will fail to ingest until ffmpeg "
            f"is available. Place a static {FFMPEG_NAME} next to {EXECUTABLE_NAME}, "
            "or accept the app's first-run download prompt. Audio-only files need "
            "no ffmpeg."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
