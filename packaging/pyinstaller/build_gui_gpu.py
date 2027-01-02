"""Build a CUDA-enabled desktop GUI executable.

    python packaging/pyinstaller/build_gui_gpu.py [--onefile]

Equivalent to `build_gui.py --gpu`: requires CUDA-enabled torch/torchvision
(install `requirements-gpu.txt` first) and writes to `dist-gpu/`.
"""

from __future__ import annotations

from build_gui import main

if __name__ == "__main__":
    raise SystemExit(main(gpu_default=True))
