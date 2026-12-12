from __future__ import annotations

import argparse
import hashlib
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
    machine = platform.machine().lower()
    if system == "darwin" and machine != "arm64":
        parser.error("精度 Max 需要 Apple Silicon 原生 arm64 Python；Intel Mac 可使用快速版。")
    folder = ROOT / f".venv-max-{system}-{machine}"
    python = folder / ("Scripts/python.exe" if system == "windows" else "bin/python")
    ready = folder / ".installed"
    backend = os.getenv("UV_TORCH_BACKEND", "cpu" if args.device == "cpu" else "auto") if system == "windows" else "native"
    signature = backend + ":" + hashlib.sha256((ROOT / "pyproject.toml").read_bytes()).hexdigest()
    previous = ready.read_text(encoding="utf-8").strip() if ready.exists() else ""
    if args.install or not python.exists() or previous != signature:
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit("首次配置请先安装 uv：https://docs.astral.sh/uv/getting-started/installation/")
        if not python.exists():
            subprocess.run([uv, "venv", "--python", "3.12", str(folder)], cwd=ROOT, check=True)
        install = [uv, "pip", "install", "--python", str(python)]
        if system == "windows":
            install.extend(["--torch-backend", backend])
            if args.install or (ready.exists() and previous.partition(":")[0] != backend):
                install.extend(["--reinstall-package", "torch"])
        subprocess.run([*install, "-e", ".[max]"], cwd=ROOT, check=True)
        ready.write_text(signature, encoding="utf-8")
    command = [str(python), "-m", "hymy_rag", "serve", "--max", "--port", str(args.port)]
    env = {**os.environ, "HYMY_DEVICE": args.device, "HYMY_RETRIEVAL_BACKEND": "local", "PYTHONUTF8": "1"}
    raise SystemExit(subprocess.call(command, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
