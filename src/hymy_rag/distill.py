from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .io import iter_jsonl, write_text
from .models import TaggedQuote


CORE_TYPES = {"思维方式", "价值观", "方法论"}


def export_corpora(tagged_path: Path, output_dir: Path) -> tuple[int, int]:
    quotes = _core_quotes(tagged_path)
    domain_count = _export_domains(quotes, output_dir)
    write_text(output_dir / "_master.md", _render_master_markdown(quotes))
    return domain_count, len(quotes)


def export_domain_corpora(tagged_path: Path, output_dir: Path) -> int:
    return _export_domains(_core_quotes(tagged_path), output_dir)


def export_master_corpus(tagged_path: Path, output_path: Path) -> int:
    quotes = _core_quotes(tagged_path)
    write_text(output_path, _render_master_markdown(quotes))
    return len(quotes)


def _core_quotes(tagged_path: Path) -> list[TaggedQuote]:
    return sorted(
        (TaggedQuote.from_dict(row) for row in iter_jsonl(tagged_path) if row.get("type") in CORE_TYPES),
        key=lambda quote: (quote.date == "unknown", quote.date, quote.id),
    )


def _export_domains(quotes: list[TaggedQuote], output_dir: Path) -> int:
    grouped: dict[str, list[TaggedQuote]] = defaultdict(list)
    for quote in quotes:
        for domain in dict.fromkeys(quote.domains or ["未分类"]):
            grouped[domain].append(quote)

    output_dir.mkdir(parents=True, exist_ok=True)
    for domain, items in grouped.items():
        target = output_dir / f"{_slugify(domain)}.md"
        write_text(target, _render_domain_markdown(domain, items))
    return len(grouped)


def _render_domain_markdown(domain: str, quotes: list[TaggedQuote]) -> str:
    lines = [
        f"# {domain} 领域语料",
        "",
        "以下内容已经筛选为更适合蒸馏思维 DNA 的长期资产语录。",
        "",
    ]
    for index, quote in enumerate(quotes, 1):
        meta = " | ".join(
            [
                quote.date or "unknown",
                quote.type or "unknown",
                f"置信:{quote.confidence or 'unknown'}",
            ]
        )
        lines.extend(
            [
                f"## {index}. {meta}",
                quote.content,
            ]
        )
        if quote.one_line_summary:
            lines.append(f"摘要：{quote.one_line_summary}")
        if quote.key_concepts:
            lines.append(f"关键词：{'、'.join(quote.key_concepts)}")
        if quote.context_hint:
            lines.append(f"上下文：{quote.context_hint}")
        if quote.source_question:
            lines.append(f"原问题：{quote.source_question}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _render_master_markdown(quotes: list[TaggedQuote]) -> str:
    lines = [
        "# 元思维总语料",
        "",
        "以下内容来自所有领域中被判定为思维方式、价值观、方法论的语录，可用于总纲蒸馏。",
        "",
    ]
    for index, quote in enumerate(quotes, 1):
        domains = "、".join(quote.domains or ["未分类"])
        meta = " | ".join(
            [
                quote.date or "unknown",
                domains,
                quote.type or "unknown",
                f"置信:{quote.confidence or 'unknown'}",
            ]
        )
        lines.extend([f"## {index}. {meta}", quote.content])
        if quote.one_line_summary:
            lines.append(f"摘要：{quote.one_line_summary}")
        if quote.key_concepts:
            lines.append(f"关键词：{'、'.join(quote.key_concepts)}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _slugify(text: str) -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in text.strip())
    slug = slug.strip("_")
    return slug or "untitled"
