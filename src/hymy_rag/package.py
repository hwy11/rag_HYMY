from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from .io import write_text


class PersonaPromptMissingError(RuntimeError):
    pass


def build_prompt_package(
    question: str,
    results: list[dict[str, Any]],
    template_path: Path,
    persona_dir: Path,
    output_path: Path | None,
    current_context: str = "",
    persona_name: str = "meta_thinking.md",
    max_tokens: int | None = None,
) -> str:
    template = template_path.read_text(encoding="utf-8")
    persona = _load_persona(persona_dir, persona_name=persona_name)
    retrieved = _format_results(results)
    context_block = _format_context_block(current_context)

    def render(prompt: str, quotes: str) -> str:
        return template.format(persona=prompt, retrieved_quotes=quotes, question=question,
                               context_block=context_block,
                               current_date=date.today().isoformat(),
                               current_context=current_context.strip() or "暂无补充上下文。")

    package = render(persona, retrieved)
    if max_tokens and max_tokens > 0 and estimate_tokens(package) > max_tokens:
        available = 2 * max_tokens - len(render("", ""))
        if available < 64:
            raise ValueError("预算不足以保留问题和背景，请提高 token 上限。")
        first = _format_results(results[:1])
        persona = _shorten(persona, available - min(len(first), available // 2))
        remaining = available - len(persona)
        if len(first) > remaining and results:
            row = results[0]
            reference = row.get("id") or row.get("quote_id") or row.get("source_id")
            retrieved = f"[{reference}] {row['content']}" if reference else row["content"]
        package = render(persona, _shorten(retrieved, remaining))
        if estimate_tokens(package) > max_tokens:
            raise ValueError("模板超出预算，请提高 token 上限。")
    if output_path is not None:
        write_text(output_path, package)
    return package


def _load_persona(persona_dir: Path, persona_name: str) -> str:
    """
    加载大模型人设（Persona）文件。
    该文件通常包含大模型回答问题时的规则、语气、思考框架等。
    """
    persona_path = (persona_dir / persona_name).resolve()
    expected_root = persona_dir.resolve()
    if expected_root not in persona_path.parents and persona_path != expected_root:
        raise PersonaPromptMissingError("persona 文件路径越界，请检查 --persona 参数")
    if not persona_path.exists() or not persona_path.is_file():
        raise PersonaPromptMissingError("请先手动蒸馏 meta_thinking.md，参考 prompts/distill_master_prompt.md")
    return persona_path.read_text(encoding="utf-8").strip()


def _format_results(results: list[dict[str, Any]]) -> str:
    """
    把检索回来的原始 JSON 结构数据，格式化成大模型容易理解的 Markdown 文本片段。
    每条结果包含：编号、时间、领域、类型、召回得分、原问题以及回答正文。
    """
    if not results:
        return "没有检索到相关语录。"
    blocks: list[str] = []
    for index, row in enumerate(results, 1):
        domains = "、".join(row.get("domains") or [])
        meta_parts = [row.get("date", "unknown")]
        reference = row.get("id") or row.get("quote_id") or row.get("source_id")
        if reference:
            meta_parts.append(f"出处:{reference}")
        if domains:
            meta_parts.append(domains)
        meta_parts.append(str(row.get("type", "unknown")))
        if row.get("rerank_score") is not None:
            meta_parts.append(f"rerank:{row.get('rerank_score', 0)}")
        meta_parts.append(f"recall:{row.get('score', 0)}")
        if row.get("field"):
            meta_parts.append(f"field:{row.get('field')}")
        if row.get("dense_score") is not None:
            meta_parts.append(f"dense:{row.get('dense_score')}")
        if row.get("sparse_score") is not None:
            meta_parts.append(f"sparse:{row.get('sparse_score')}")
        meta = " | ".join(meta_parts)
        block = [
            f"## {index}. {meta}",
            row.get("content", ""),
        ]
        question = row.get("source_question") or row.get("trigger")
        if question:
            block.append(f"原问题：{question}")
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def _shorten(text: str, limit: int) -> str:
    marker = "…[已截断]"
    return text if len(text) <= limit else text[:limit - len(marker)].rstrip() + marker


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 1) // 2)


def _format_context_block(current_context: str) -> str:
    context = current_context.strip()
    if not context:
        return ""
    return f"\n\n---\n\n# 当下处境\n\n{context}"
