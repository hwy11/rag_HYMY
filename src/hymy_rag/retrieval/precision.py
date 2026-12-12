from __future__ import annotations

import math
import os
import re
from functools import lru_cache
from importlib.util import find_spec
from threading import Lock
from typing import Any

from ..config import LOCAL_MODEL_ROOT, _detect_device
from . import encoder
from .local import _tokens


MODEL = "Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
FILES = {
    "config.json": "d479c427a9ca5295218063d4f9aca4f297ab4ac27487cca7af42c84643d51ef0",
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors": "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b",
}
MODEL_PATH = LOCAL_MODEL_ROOT / MODEL
POOL = 64
CONTEXT_LIMIT = 240
CONSTRAINT = re.compile(
    r"必须|只能|不能|不得|无法|不接受|不考虑|不允许|不超过|不能低于|至少|最多|不愿|不要|不想|"
    r"预算|限制|约束|底线|要求|前提|上限|下限|期限|目标|优先|希望|绝不|\b(?:must|only|cannot|budget)\b", re.I
)
_lock = Lock()
PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    '<|im_start|>user\n<Instruct>: Retrieve the original Chinese question and response or post '
    'most relevant to the query. Match the specific situation, constraints and intent, even when '
    'the response is short or indirect.\n<Query>: '
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def installed() -> bool:
    return all((MODEL_PATH / name).is_file() for name in FILES) and all(
        find_spec(name) is not None for name in ("torch", "transformers", "safetensors")
    )


def download_model() -> None:
    encoder.download_files(MODEL_PATH, f"Qwen/{MODEL}", REVISION, FILES)


def device_label() -> str:
    device = _detect_device()
    if device == "cuda":
        import torch

        return f"CUDA · {torch.cuda.get_device_name()}"
    return device.upper()


def _batch_limit(device: str) -> int:
    configured = os.getenv("HYMY_MAX_BATCH_SIZE")
    if configured is not None:
        size = int(configured)
        if size < 1:
            raise ValueError("HYMY_MAX_BATCH_SIZE 需要是正整数")
        return size
    if device == "cuda":
        import torch

        available, _ = torch.cuda.mem_get_info()
        return 24 if available >= 8 * 1024**3 else 8 if available >= 3 * 1024**3 else 2
    return 12 if device == "mps" else 4


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "…" + text[-half:]


def context_excerpt(query: str, context: str) -> str:
    text = context.strip()
    if len(text) <= CONTEXT_LIMIT:
        return text
    terms = set(_tokens(query, query=True))
    pieces = {}
    for sentence in re.split(r"(?<=[。！？；!?;])|\n+", text):
        for start in range(0, len(sentence), 36):
            piece = sentence[start:start + 56].strip()
            if piece and piece not in pieces:
                overlap = len(terms.intersection(_tokens(piece)))
                constraints = list(CONSTRAINT.finditer(piece))
                weight = 12 * bool(constraints) + 4 * bool(re.search(r"\d", piece)) + min(overlap, 8)
                pieces[piece] = (weight, len(constraints), -constraints[0].start() if constraints else 0)
            if start + 56 >= len(sentence):
                break
    selected = []
    remaining = CONTEXT_LIMIT
    for piece in sorted(pieces, key=pieces.get, reverse=True):
        if len(piece) <= remaining:
            selected.append(piece)
            remaining -= len(piece) + 1
    return "\n".join(selected)


def _passage(row: dict[str, Any]) -> str:
    source = row.get("source_question") or row.get("trigger")
    answer = _clip(row["content"], 1100)
    return f"原问题：{_clip(source, 1100)}\n回答：{answer}" if source else answer


class Reranker:
    def __init__(self) -> None:
        if not installed():
            raise RuntimeError('精度 Max 未就绪。请安装 pip install -e ".[max]" 并运行 python -m hymy_rag prepare-max')
        for name, digest in FILES.items():
            encoder.verify_file(MODEL_PATH / name, digest)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = _detect_device()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, local_files_only=True, use_safetensors=True,
            dtype=torch.float32 if self.device == "cpu" else torch.float16,
        ).eval().to(self.device)
        self.batch_limit = _batch_limit(self.device)
        self.yes, self.no = self.tokenizer.convert_tokens_to_ids(["yes", "no"])
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)

    def score(self, query: str, passages: tuple[str, ...]) -> tuple[float, ...]:
        torch = self.torch
        texts = [f"{query}\n<Document>: {passage}".replace("<|", "＜|") for passage in passages]
        encoded = self.tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        sequences = [self.prefix + (ids if len(ids) <= 1920 else ids[:1280] + ids[-640:]) + self.suffix for ids in encoded]
        order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]), reverse=True)
        result = [0.0] * len(order)
        with torch.inference_mode():
            while order:
                budget = 4096 if self.device == "cuda" and self.batch_limit > 12 else 2048
                size = min(self.batch_limit, max(1, budget // len(sequences[order[0]])))
                batch = order[:size]
                try:
                    margins = self._forward([sequences[index] for index in batch])
                except torch.cuda.OutOfMemoryError:
                    if self.device != "cuda" or len(batch) == 1:
                        raise
                    self.batch_limit = len(batch) // 2
                    continue
                order = order[size:]
                for index, margin in zip(batch, margins, strict=True):
                    if not math.isfinite(margin):
                        raise RuntimeError("精排模型输出异常，未返回不可靠的结果。")
                    result[index] = margin
        return tuple(result)

    def _forward(self, sequences: list[list[int]]) -> list[float]:
        inputs = self.tokenizer.pad({"input_ids": sequences}, padding=True, pad_to_multiple_of=32, return_tensors="pt")
        logits = self.model(**inputs.to(self.device), use_cache=False, logits_to_keep=1).logits[:, -1]
        return (logits[:, self.yes] - logits[:, self.no]).float().tolist()


@lru_cache(maxsize=1)
def _model() -> Reranker:
    return Reranker()


@lru_cache(maxsize=8)
def _scores(query: str, passages: tuple[str, ...]) -> tuple[float, ...]:
    return _model().score(query, passages)


def rerank(query: str, candidates: list[dict[str, Any]], top_k: int, context: str = "") -> list[dict[str, Any]]:
    if not candidates:
        return []
    prompt = _clip(query, 600)
    excerpt = context_excerpt(query, context)
    if excerpt:
        prompt += "\n背景：" + excerpt
    passages = tuple(_passage(row) for row in candidates)
    unique = tuple(dict.fromkeys(passages))
    with _lock:
        scores = dict(zip(unique, _scores(prompt, unique), strict=True))
    ranked = []
    for rank, (row, passage) in enumerate(zip(candidates, passages, strict=True), 1):
        margin = scores[passage]
        combined = margin + 2.0 * row["score"]
        ranked.append({**row, "recall_rank": rank, "rerank_score": round(margin, 5),
                       "final_score": round(combined, 5), "candidate_count": len(candidates)})
    ranked.sort(key=lambda row: row["final_score"], reverse=True)
    return ranked[:top_k]
