from __future__ import annotations

import os
from functools import cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

BACKENDS = ("local", "max", "sparse", "vector")
RETRIEVAL_BACKEND = os.getenv("HYMY_RETRIEVAL_BACKEND", "local").lower()
INDEX = ROOT / "data" / "index" / "quotes_index.json"
TAGGED = ROOT / "data" / "processed" / "quotes_tagged.jsonl"
PROCESSED = ROOT / "data" / "processed" / "quotes_clean.jsonl"
DISTILL_DIR = ROOT / "data" / "distill"
VECTOR_DB_PATH = ROOT / "data" / "qdrant_db"
EMBEDDING_MODEL = os.getenv("HYMY_EMBEDDING_MODEL", "BAAI/bge-m3")
RERANKER_MODEL = os.getenv("HYMY_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
RECALL_TOP_K = int(os.getenv("HYMY_RECALL_TOP_K", "100"))
FINAL_TOP_K = int(os.getenv("HYMY_FINAL_TOP_K", "8"))
DENSE_WEIGHT = float(os.getenv("HYMY_DENSE_WEIGHT", "0.7"))
SPARSE_WEIGHT = float(os.getenv("HYMY_SPARSE_WEIGHT", "0.3"))
# 问答检索：原问题 7，原问题+回答 3；无原问题的原创帖在召回/精排阶段额外加权。
TRIGGER_FIELD_WEIGHT = float(os.getenv("HYMY_TRIGGER_FIELD_WEIGHT", "0.7"))
TRIGGER_CONTENT_FIELD_WEIGHT = float(os.getenv("HYMY_TRIGGER_CONTENT_FIELD_WEIGHT", "0.3"))
ORIGINAL_POST_BOOST = float(os.getenv("HYMY_ORIGINAL_POST_BOOST", "1.25"))
COLLECTION_NAME = "hymy_quotes"
HF_CACHE_DIR = Path.home() / ".cache" / "huggingface"
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
LOCAL_MODEL_ROOT = ROOT / "models"


@cache
def _detect_device() -> str:
    requested = os.getenv("HYMY_DEVICE", "auto").strip().lower()
    if requested not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError("HYMY_DEVICE 仅支持 auto、cuda、mps、cpu")
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError as error:
        if requested != "auto":
            raise RuntimeError("没有安装 PyTorch，无法使用指定的加速设备。") from error
        return "cpu"
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if requested in ("auto", "mps") and mps is not None and mps.is_available():
        return "mps"
    if requested != "auto":
        raise RuntimeError(f"指定的 {requested.upper()} 不可用，请检查驱动和 PyTorch，或设置 HYMY_DEVICE=auto。")
    return "cpu"


def _default_batch_size(device: str) -> int:
    if device == "cuda":
        return 32
    if device == "mps":
        return 8
    return 8


def __getattr__(name: str) -> str | int:
    if name == "DEVICE":
        return _detect_device()
    if name == "ENCODE_BATCH_SIZE":
        return int(os.getenv("HYMY_ENCODE_BATCH_SIZE", str(_default_batch_size(_detect_device()))))
    raise AttributeError(name)
