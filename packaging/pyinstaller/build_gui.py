"""Build the desktop GUI and seed its distribution config.

    python packaging/pyinstaller/build_gui.py                      # portable folder (onedir)
    python packaging/pyinstaller/build_gui.py --onefile            # single executable (onefile)
    python packaging/pyinstaller/build_gui.py --gpu [--onefile]    # CUDA build -> dist-gpu/

Runs PyInstaller (mrag-gui.spec) then refreshes `.env.example` next to the
executable and seeds `.env` from it only if missing (never overwrites live
keys), so the distribution never contains real secrets. The recipient configures
via the GUI (Settings) or by editing the seeded `.env` directly.

GPU builds require CUDA-enabled torch/torchvision (see requirements-gpu.txt).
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


def _check_gpu_stack() -> bool:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(
            "GPU build requires CUDA-enabled torch/torchvision. Install "
            f"requirements-gpu.txt first ({exc}).",
            file=sys.stderr,
        )
        return False
    cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
    if not cuda_version:
        print(
            "GPU build requested, but the installed torch is CPU-only "
            f"({torch.__version__}). Install requirements-gpu.txt first, choosing "
            "the CUDA wheel index that matches the target NVIDIA driver.",
            file=sys.stderr,
        )
        return False
    try:
        cuda_ready = bool(torch.cuda.is_available())
    except Exception:
        cuda_ready = False
    if not cuda_ready:
        print(
            f"CUDA-enabled torch {torch.__version__} (CUDA {cuda_version}) detected, "
            "but no usable GPU/driver is available on this build host. The bundle "
            "will still include the CUDA runtime and use the GPU on the target."
        )
    return True


def main(argv: list[str] | None = None, *, gpu_default: bool = False) -> int:
    parser = argparse.ArgumentParser(description="Build the MultiModalRAG desktop GUI.")
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="build a single-file executable instead of a portable folder",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=gpu_default,
        help="require CUDA-enabled torch and build into dist-gpu/",
    )
    args = parser.parse_args(argv)

    if shutil.which("pyinstaller") is None:
        print(
            "pyinstaller not found. Install the build extra first: "
            'pip install -e ".[gui,build]"  (or: pip install pyinstaller)',
            file=sys.stderr,
        )
        return 1
    if args.gpu and not _check_gpu_stack():
        return 1

    dist_root = ROOT / ("dist-gpu" if args.gpu else "dist")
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
            str(dist_root),
            "--workpath",
            str(ROOT / "build"),
            str(HERE / "mrag-gui.spec"),
        ],
        cwd=str(ROOT),
        env=env,
    )
    if result.returncode != 0:
        return result.returncode

    dist = dist_root if args.onefile else dist_root / "MultiModalRAG"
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
    mode = "GPU (CUDA)" if args.gpu else "CPU"
    if args.onefile:
        print(
            f"\nBuilt {mode} single-file executable: {executable}. Run {EXECUTABLE_NAME}; "
            "the first launch creates .env next to it from the bundled template. Set "
            "providers/keys in Settings (or edit .env), then restart. The single-file "
            "executable is slower to start than the portable folder."
        )
    else:
        print(
            f"\nBuilt {mode} portable folder: {executable.parent}. Run {EXECUTABLE_NAME}, "
            "set providers/keys in Settings (or edit .env), then restart. Keep .env "
            "next to the executable and launch from that folder."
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
