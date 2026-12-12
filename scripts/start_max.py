from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="启动本机精度 Max 工作台")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default=os.getenv("HYMY_DEVICE", "auto"))
    parser.add_argument("--install", action="store_true", help="重新检查运行依赖")
    args = parser.parse_args()
    system = platform.system().lower()
    folder = ROOT / f".venv-max-{system}-{platform.machine().lower()}"
    python = folder / ("Scripts/python.exe" if system == "windows" else "bin/python")
    ready = folder / ".installed"
    if args.install or not python.exists() or not ready.exists():
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit("首次配置请先安装 uv：https://docs.astral.sh/uv/getting-started/installation/")
        if not python.exists():
            subprocess.run([uv, "venv", "--python", "3.12", str(folder)], cwd=ROOT, check=True)
        install = [uv, "pip", "install", "--python", str(python)]
        if system == "windows":
            backend = os.getenv("UV_TORCH_BACKEND", "cpu" if args.device == "cpu" else "auto")
            install.extend(["--torch-backend", backend])
            if args.install:
                install.extend(["--reinstall-package", "torch"])
        subprocess.run([*install, "-e", ".[max]"], cwd=ROOT, check=True)
        ready.touch()
    command = [str(python), "-m", "hymy_rag", "serve", "--max", "--port", str(args.port)]
    env = {**os.environ, "HYMY_DEVICE": args.device, "HYMY_RETRIEVAL_BACKEND": "local", "PYTHONUTF8": "1"}
    raise SystemExit(subprocess.call(command, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
