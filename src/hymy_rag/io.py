from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Iterator, TextIO


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@contextmanager
def _atomic_writer(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp as file:
            yield file
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_text(path: Path, text: str) -> None:
    with _atomic_writer(path) as file:
        file.write(text)


def write_json(path: Path, data: Any) -> None:
    with _atomic_writer(path) as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.isspace():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise json.JSONDecodeError(f"{path}:{number}: {exc.msg}", line, exc.pos) from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as file:
        return sum(not line.isspace() for line in file)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    encoder = json.JSONEncoder(ensure_ascii=False)
    with _atomic_writer(path) as file:
        for row in rows:
            file.write(encoder.encode(row) + "\n")


def merge_jsonl_by_id(
    existing_path: Path,
    new_rows: Iterable[dict[str, Any]],
    id_field: str = "id",
) -> list[dict[str, Any]]:
    """按 id 合并 jsonl：新数据覆盖同 id 旧记录，用于增量 ingest / import-tagged。"""
    merged: dict[str, dict[str, Any]] = {}
    for rows in (iter_jsonl(existing_path), new_rows):
        for row in rows:
            key = str(row[id_field]).strip() if row.get(id_field) is not None else ""
            if key:
                merged[key] = row
    return list(merged.values())
