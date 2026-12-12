from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .config import DISTILL_DIR, INDEX, PROCESSED, RETRIEVAL_BACKEND, ROOT, TAGGED
from .io import iter_jsonl, read_json, write_json
from .package import PersonaPromptMissingError, estimate_tokens, build_prompt_package
from .retrieval.local import index_info, local_path
from .retrieval import precision
from .search import search_index
from .status import _index_doc_count, build_status_report


STATIC = Path(__file__).with_name("static")
PERSONA_DIR = ROOT / "persona"
CLIPBOARD = ROOT / "clipboard.md"
PACKAGE_TEMPLATE = ROOT / "prompts" / "package_template.md"
HISTORY_PATH = ROOT / "data" / "web_history.json"
_history_lock = Lock()


class GenerateRequest(BaseModel):
    backend: Literal["local", "max"] | None = None
    question: str = Field(min_length=1, max_length=4096)
    context: str = Field(default="", max_length=32000)
    persona: str = Field(default="meta_thinking.md", max_length=255)
    domains: list[str] = Field(default_factory=list, max_length=100)
    quote_types: list[str] = Field(default_factory=list, max_length=100)
    time_sensitivities: list[str] = Field(default_factory=list, max_length=100)
    date_from: date | None = None
    top_k: int = Field(default=8, ge=1, le=20)
    max_tokens: int = Field(default=0, ge=0)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("请输入问题")
        return value.strip()


def _history() -> list[dict[str, Any]]:
    try:
        data = read_json(HISTORY_PATH)
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    return data[:20] if isinstance(data, list) else []


@lru_cache(maxsize=2)
def _metadata(backend: str, version: tuple) -> dict[str, Any]:
    domains = Counter()
    kinds = Counter()
    times = Counter()
    for row in iter_jsonl(TAGGED):
        domains.update(row.get("domains", []))
        kinds[row.get("type", "unknown")] += 1
        times[row.get("time_sensitivity", "unknown")] += 1
    count, semantic = index_info(INDEX) if backend in ("local", "max") else (_index_doc_count(INDEX), False)
    return {
        "domains": [name for name, _ in domains.most_common()], "domain_counts": dict(domains),
        "quote_types": sorted(kinds), "type_counts": dict(kinds),
        "time_sensitivities": sorted(times), "time_counts": dict(times),
        "count": count, "backend": RETRIEVAL_BACKEND, "semantic": semantic,
        "personas": sorted(path.name for path in PERSONA_DIR.glob("*.md") if path.is_file()),
        "status": build_status_report(ROOT / "data/raw", PROCESSED, TAGGED, INDEX, PERSONA_DIR, DISTILL_DIR, index_count=count),
    }


def _retrieve(request: GenerateRequest, default_backend: str) -> dict[str, Any]:
    start = perf_counter()
    backend = request.backend or default_backend
    try:
        results = search_index(
            INDEX, request.question, top_k=request.top_k, domains=request.domains,
            quote_types=request.quote_types, time_sensitivities=request.time_sensitivities,
            date_from=request.date_from.isoformat() if request.date_from else None,
            backend=backend, context=request.context,
        )
        device = precision.device_label() if backend == "max" and results else None
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        raise HTTPException(400, str(error)) from error
    elapsed = (perf_counter() - start) * 1000
    for row in results:
        row["summary"] = row.get("one_line_summary", "")
        row.setdefault("time_sensitivity", "unknown")
    return {"retrieved": results, "elapsed_ms": round(elapsed, 2), "backend": backend, "device": device}


def create_app(default_max: bool = False) -> FastAPI:
    app = FastAPI(title="HYMY 语录库")
    default_backend = "max" if default_max else RETRIEVAL_BACKEND
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        files = (TAGGED, PROCESSED, INDEX, INDEX.with_suffix(".vector.json"), local_path(INDEX), PERSONA_DIR, DISTILL_DIR)
        version = tuple((path, path.stat().st_mtime_ns if path.exists() else None) for path in files)
        data = _metadata(default_backend, version)
        return {**data, "backend": default_backend, "max_ready": data["semantic"] and precision.installed(),
                "history": _history()}

    @app.post("/api/search")
    def search(request: GenerateRequest) -> dict[str, Any]:
        return _retrieve(request, default_backend)

    @app.post("/api/generate")
    def generate(request: GenerateRequest) -> dict[str, Any]:
        result = _retrieve(request, default_backend)
        with _history_lock:
            try:
                package = build_prompt_package(
                    question=request.question, results=result["retrieved"], template_path=PACKAGE_TEMPLATE,
                    persona_dir=PERSONA_DIR, output_path=CLIPBOARD, current_context=request.context,
                    persona_name=request.persona, max_tokens=request.max_tokens,
                )
            except (OSError, PersonaPromptMissingError, ValueError) as error:
                raise HTTPException(400, str(error)) from error
            estimate = estimate_tokens(package)
            snapshot = {**request.model_dump(mode="json"), "backend": result["backend"],
                        "timestamp": datetime.now().isoformat(sep=" ", timespec="seconds"),
                        "token_estimate": estimate}
            history = [snapshot, *_history()[:19]]
            write_json(HISTORY_PATH, history)
        return {**result, "markdown": package, "token_estimate": estimate, "history": history,
                "clipboard_path": str(CLIPBOARD)}

    return app
