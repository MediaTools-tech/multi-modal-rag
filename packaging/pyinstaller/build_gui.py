"""Build the desktop GUI and seed its distribution config.

    python packaging/pyinstaller/build_gui.py            # portable folder (onedir)
    python packaging/pyinstaller/build_gui.py --onefile  # single executable (onefile)

Runs PyInstaller (mrag-gui.spec) then refreshes `.env.example` next to the
executable and seeds `.env` from it only if missing (never overwrites live
keys), so the distribution never contains real secrets. The recipient configures
via the GUI (Settings) or by editing the seeded `.env` directly.

PyInstaller does not cross-compile: run this on the target OS (Windows for the
`.exe`, Linux for the Linux binary).
"""

from __future__ import annotations

import argparse
import os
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
    parser = argparse.ArgumentParser(description="Build the MultiModalRAG desktop GUI.")
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="build a single-file executable instead of a portable folder",
    )
    args = parser.parse_args()

    if shutil.which("pyinstaller") is None:
        print(
            "pyinstaller not found. Install the build extra first: "
            'pip install -e ".[gui,build]"  (or: pip install pyinstaller)',
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    env["MRAG_ONEFILE"] = "1" if args.onefile else "0"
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
        env=env,
    )
    if result.returncode != 0:
        return result.returncode

    dist = ROOT / "dist" if args.onefile else ROOT / "dist" / "MultiModalRAG"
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
    if args.onefile:
        print(
            f"Recipient: run {EXECUTABLE_NAME}; the first launch creates .env next to it "
            "from the bundled template. Set providers/keys in Settings (or edit .env), "
            "then restart. The single-file executable is slower to start than the portable "
            "folder."
        )
    else:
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
