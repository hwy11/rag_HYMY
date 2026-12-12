from __future__ import annotations

import hashlib
import os
import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.request import urlopen

from ..config import LOCAL_MODEL_ROOT


MODEL = "bge-small-zh-v1.5"
REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
FILES = {
    "onnx/model_int8.onnx": "b9837c19ce154ff0726d398ee77abbc03a7faf0476c6f93016c84e531be7ebb5",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
}
MODEL_PATH = LOCAL_MODEL_ROOT / MODEL
_load_lock = Lock()


def installed() -> bool:
    return all((MODEL_PATH / Path(name).name).is_file() for name in FILES)


def verify_file(path: Path, digest: str) -> None:
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != digest:
        raise ValueError(f"模型校验失败：{path}，请移除损坏的文件并重新安装对应模型")


def download_model() -> None:
    download_files(MODEL_PATH, f"Xenova/{MODEL}", REVISION, FILES)


def download_files(directory: Path, repo: str, revision: str, files: dict[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as folder:
        for name, digest in files.items():
            target = directory / Path(name).name
            if target.exists():
                verify_file(target, digest)
                continue
            temp = Path(folder) / target.name
            endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
            if not endpoint.startswith("https://"):
                raise ValueError("HF_ENDPOINT 必须使用 HTTPS")
            url = f"{endpoint}/{repo}/resolve/{revision}/{name}"
            with urlopen(url, timeout=90) as response, temp.open("wb") as output:
                shutil.copyfileobj(response, output)
            verify_file(temp, digest)
            temp.replace(target)


class Encoder:
    def __init__(self) -> None:
        if not installed():
            raise RuntimeError("缺少本地语义模型，请运行 build-index --semantic 或用 --no-semantic 重建")
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError('请先安装语义检索依赖：pip install -e ".[semantic]"') from error
        for name, digest in FILES.items():
            verify_file(MODEL_PATH / Path(name).name, digest)
        self.np = np
        self.tokenizer = Tokenizer.from_file(str(MODEL_PATH / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=384)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(MODEL_PATH / "model_int8.onnx"), options, providers=["CPUExecutionProvider"])

    def encode(self, texts: list[str]):
        np = self.np
        encodings = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encodings], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encodings], dtype=np.int64),
        }
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        vectors = hidden[:, 0, :]
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def matrix(self, texts: list[str]) -> bytes:
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        matrix = self.np.empty((len(texts), 512), dtype="<f4")
        for start in range(0, len(order), 24):
            batch = order[start:start + 24]
            matrix[batch] = self.encode([texts[index] for index in batch])
        return matrix.tobytes()

    def query(self, question: str):
        return self.encode(["为这个句子生成表示以用于检索相关文章：" + question])[0]


@lru_cache(maxsize=1)
def _load() -> Encoder:
    return Encoder()


def get_encoder() -> Encoder:
    with _load_lock:
        return _load()
