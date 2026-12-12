from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from ..io import read_jsonl
from ..models import TaggedQuote
from . import encoder


WORDS = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")
STOP = frozenset("怎么 什么 为什 么办 如何 有没有 应该 该不 不该 要不 不要 还是 自己 一个 请问 觉得 可以 我们 现在 时候 幻哥 这个 那个 是不 不是 有没 没有 了呢".split())
SCHEMA = """
    CREATE TABLE info (generation TEXT, count INTEGER, model TEXT, source_sha256 TEXT);
    CREATE TABLE docs (id INTEGER PRIMARY KEY, payload TEXT, kind TEXT, day TEXT, sensitivity TEXT);
    CREATE TABLE domains (domain TEXT, doc INTEGER, PRIMARY KEY(domain, doc)) WITHOUT ROWID;
    CREATE VIRTUAL TABLE terms USING fts5(question, answer, concepts, content='');
    CREATE TABLE embeddings (matrix BLOB);
"""


def local_path(index_path: Path) -> Path:
    return index_path.with_suffix(".sqlite3")


@lru_cache(maxsize=8)
def _source_hash(path: Path, version: tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> str:
    path = path.resolve()
    info = path.stat()
    return _source_hash(path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


def is_current(index_path: Path, tagged_path: Path) -> bool:
    try:
        with closing(_connect(index_path)) as db:
            info = db.execute("SELECT source_sha256, model FROM info").fetchone()
        return bool(info and info[1] in ("", encoder.REVISION) and info[0] == _fingerprint(tagged_path))
    except (OSError, sqlite3.Error):
        return False


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def _tokens(text: str, *, query: bool = False) -> list[str]:
    tokens = []
    for word in WORDS.findall(_normalize(text)):
        if word.isascii():
            tokens.append(word)
            continue
        if not query or len(word) == 1:
            tokens.extend(word)
        tokens.extend(word[index:index + 2] for index in range(len(word) - 1))
    if query:
        unique = list(dict.fromkeys(tokens))
        return ([term for term in unique if term not in STOP] or unique)[:64]
    return tokens


def _passage(question: str, answer: str) -> str:
    if not question:
        return answer
    if len(question) > 260:
        question = question[:120] + "…" + question[-140:]
    return f"{question}\n{answer}"


def build(tagged_path: Path, index_path: Path, semantic: bool | None) -> tuple[int, str]:
    source_hash = _fingerprint(tagged_path) if tagged_path.is_file() else None
    rows = read_jsonl(tagged_path)
    if not rows or not source_hash:
        raise ValueError("缺少已打标语料，未改动原索引。请先运行 import-tagged。")
    if semantic is True:
        encoder.download_model()
    model = encoder.REVISION if semantic is not False and encoder.installed() else ""
    target = local_path(index_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as stage:
        database = Path(stage) / target.name
        with closing(sqlite3.connect(database)) as db, db:
            db.executescript(SCHEMA)
            passages = []
            for number, row in enumerate(rows, 1):
                doc = TaggedQuote.from_dict(row)
                question = doc.source_question or str(row.get("trigger") or "")
                payload = {**doc.to_dict(), "source_question": question}
                db.execute("INSERT INTO docs VALUES (?, ?, ?, ?, ?)", (
                    number, json.dumps(payload, ensure_ascii=False), doc.type, doc.date[:10], doc.time_sensitivity,
                ))
                db.executemany("INSERT INTO domains VALUES (?, ?)", [(name, number) for name in set(doc.domains)])
                concepts = " ".join([*doc.key_concepts, doc.one_line_summary, *doc.domains])
                fields = (" ".join(_tokens(text)) for text in (question, doc.content, concepts))
                db.execute("INSERT INTO terms(rowid, question, answer, concepts) VALUES (?, ?, ?, ?)", (number, *fields))
                if model:
                    passages.append(_passage(question, doc.content))
            db.execute("INSERT INTO terms(terms) VALUES ('optimize')")
            if model:
                matrix = encoder.get_encoder().matrix(passages)
                db.execute("INSERT INTO embeddings VALUES (?)", (matrix,))
            db.execute("INSERT INTO info VALUES (?, ?, ?, ?)", (uuid4().hex, len(rows), model, source_hash))
        if _fingerprint(tagged_path) != source_hash:
            raise RuntimeError("建库期间语料发生变化，原索引未改动，请重新建库。")
        database.replace(target)
    return len(rows), model


def _connect(index_path: Path) -> sqlite3.Connection:
    path = local_path(index_path).resolve()
    if not path.is_file():
        raise FileNotFoundError("缺少本地索引，请运行 python -m hymy_rag build-index")
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)


def index_info(index_path: Path) -> tuple[int, bool]:
    if not local_path(index_path).is_file():
        return 0, False
    with closing(_connect(index_path)) as db:
        count, model = db.execute("SELECT count, model FROM info").fetchone()
    return count, bool(model)


@lru_cache(maxsize=2)
def _matrix(generation: str, path: Path):
    with closing(_connect(path)) as db:
        data = db.execute("SELECT matrix FROM embeddings JOIN info WHERE generation = ?", (generation,)).fetchone()
    if not data:
        raise RuntimeError("索引刚刚更新，请重新检索。")
    return encoder.get_encoder().np.frombuffer(data[0], dtype="<f4").reshape(-1, 512)


def _allowed(db: sqlite3.Connection, domains: list[str], kinds: list[str], times: list[str], date_from: str | None) -> set[int] | None:
    clauses = []
    args = []
    for column, values in (("domain", domains), ("kind", kinds), ("sensitivity", times)):
        if values:
            match = f"{column} IN ({','.join('?' for _ in values)})"
            if column == "domain":
                match = f"id IN (SELECT doc FROM domains WHERE {match})"
            clauses.append(match)
            args.extend(values)
    if date_from:
        clauses.append("day != 'unknown' AND day >= ?")
        args.append(date_from[:10])
    if not clauses:
        return None
    return {row[0] for row in db.execute("SELECT id FROM docs WHERE " + " AND ".join(clauses), args)}


def _lexical(db: sqlite3.Connection, terms: list[str], limit: int, allowed: set[int] | None) -> dict[int, float]:
    expression = " OR ".join(f'"{term}"' for term in terms)
    sql = "SELECT rowid, rank FROM terms WHERE terms MATCH ? AND rank MATCH 'bm25(1.5, 1.0, 0.65)' ORDER BY rank LIMIT ?"
    matches = {}
    for number, rank in db.execute(sql, (expression, limit if allowed is None else -1)):
        if allowed is None or number in allowed:
            matches[number] = -rank
            if len(matches) == limit:
                break
    return matches


def _nearest(scores, allowed: set[int] | None, limit: int) -> list[int]:
    np = encoder.get_encoder().np
    if allowed is not None:
        mask = np.ones(len(scores), dtype=bool)
        mask[np.fromiter(allowed, dtype=int) - 1] = False
        scores[mask] = -np.inf
    count = min(limit, len(scores))
    best = np.argpartition(scores, -count)[-count:]
    return [int(index) + 1 for index in best[np.argsort(-scores[best])] if scores[index] >= 0.45]


def search(
    index_path: Path, query: str, top_k: int, domains: list[str], kinds: list[str],
    times: list[str], date_from: str | None, preferred: str | None,
) -> list[dict[str, Any]]:
    terms = _tokens(query, query=True)
    if not terms or top_k <= 0:
        return []
    limit = max(top_k * 4, 64)
    with closing(_connect(index_path)) as db:
        allowed = _allowed(db, domains, kinds, times, date_from)
        if allowed is not None and not allowed:
            return []
        generation, model = db.execute("SELECT generation, model FROM info").fetchone()
        lexical = _lexical(db, terms, limit, allowed)
        sparse_rank = {number: rank for rank, number in enumerate(lexical)}
        dense_rank = {}
        if model:
            if model != encoder.REVISION:
                raise RuntimeError("语义模型版本不匹配，请重新运行 build-index --semantic")
            scores = _matrix(generation, index_path) @ encoder.get_encoder().query(query)
            dense_rank = {number: rank for rank, number in enumerate(_nearest(scores, allowed, limit))}
        candidates = list(dict.fromkeys([*sparse_rank, *dense_rank]))
        if not candidates:
            return []
        best_bm25 = max(lexical.values(), default=1.0)
        normalized = _normalize(query.strip())
        ranked = []
        for start in range(0, len(candidates), 500):
            batch = candidates[start:start + 500]
            sql = f"SELECT id, payload FROM docs WHERE id IN ({','.join('?' for _ in batch)})"
            for number, payload in db.execute(sql, batch):
                row = json.loads(payload)
                question = _normalize(row["source_question"])
                answer = _normalize(row["content"])
                sparse = lexical.get(number, 0.0) / best_bm25
                dense = float(scores[number - 1]) if model else 0.0
                score = sparse * 0.24 + dense
                if number in sparse_rank:
                    score += 0.12 * 12 / (12 + sparse_rank[number])
                if number in dense_rank:
                    score += 0.28 * 12 / (12 + dense_rank[number])
                if normalized in question or normalized in answer:
                    score += 0.25
                if preferred and row.get("time_sensitivity") == preferred:
                    score += 0.05
                field = "semantic"
                if sparse:
                    question_hits = sum(term in question for term in terms)
                    answer_hits = sum(term in answer for term in terms)
                    field = "source_question" if question_hits > answer_hits else "content" if answer_hits else "concepts"
                row.update(score=round(score, 6), sparse_score=round(sparse, 5), field=field)
                if model:
                    row["dense_score"] = round(dense, 5)
                ranked.append(row)
    ranked.sort(key=lambda row: row["score"], reverse=True)
    return ranked[:top_k]
