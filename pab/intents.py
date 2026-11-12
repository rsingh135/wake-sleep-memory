"""Intent taxonomy for "what does the user want help with?".

Category names follow the 14 classes used by ProAgentBench's evaluation code, so that intent
accuracy is comparable in spirit. The raw dataset carries no intent labels, so positives are
labeled once by :mod:`pab.label_intents` and every condition is scored against that one pass.
"""

from __future__ import annotations

INTENTS: tuple[str, ...] = (
    "Uncategorized",
    "Knowledge Q&A",
    "Data Analysis",
    "Summarization",
    "Comparison & Evaluation",
    "Information Retrieval",
    "Coding & Programming",
    "Mathematical Calculation",
    "Content Generation",
    "Advice & Consultation",
    "Document Editing",
    "Creative Design",
    "Format Conversion",
    "Translation",
)

# Chinese names as used in the benchmark, so model output in either language parses.
_ZH = (
    "未分类",
    "知识问答",
    "数据分析",
    "总结归纳",
    "对比评测",
    "信息查询",
    "代码编程",
    "数学计算",
    "内容生成",
    "建议咨询",
    "文档编辑",
    "创意设计",
    "格式转换",
    "翻译",
)


def _key(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


_LOOKUP = {_key(name): name for name in INTENTS} | {
    _key(z): e for z, e in zip(_ZH, INTENTS, strict=True)
}


def normalize_intent(raw: str | None) -> str:
    """Map free-form model output to a category; unknown or empty becomes ``Uncategorized``."""
    if not raw:
        return "Uncategorized"
    key = _key(raw)
    if key in _LOOKUP:
        return _LOOKUP[key]
    # Tolerate extra words around a category name, e.g. "Coding & Programming (debugging)".
    hits = [name for k, name in _LOOKUP.items() if k and k in key]
    return max(hits, key=len) if hits else "Uncategorized"
