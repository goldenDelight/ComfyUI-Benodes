from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Sequence


_TEMPLATE_SUFFIX = "-jinja.txt"
_FORCED_REASONING_ASSIGNMENT = re.compile(
    r"\{%-?\s*set\s+(enable_thinking|reasoning)\s*=\s*(true|false)\s*-?%\}",
    re.IGNORECASE,
)
_QUOTED_LITERAL_PATTERN = re.compile(
    r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"",
    re.DOTALL,
)


def _normalize_template_key(value: str) -> str:
    return str(value or "").strip().casefold().replace("\\", "/")


def _candidate_template_keys(model_key: str) -> list[str]:
    normalized = _normalize_template_key(model_key)
    if not normalized:
        return []

    candidates: list[str] = []

    def add(value: str) -> None:
        if value and value not in candidates:
            candidates.append(value)

    add(normalized)
    add(normalized.replace("/", "_"))
    add(normalized.replace("/", "-"))

    tail = normalized.rsplit("/", 1)[-1]
    add(tail)
    add(tail.replace("_", "-"))

    return candidates


def _default_search_roots() -> list[Path]:
    module_dir = Path(__file__).resolve().parent
    roots = [module_dir / "jinja"]

    for parent_index in (2, 3):
        try:
            roots.append(module_dir.parents[parent_index] / "jinja")
        except IndexError:
            continue

    unique_roots: list[Path] = []
    for root in roots:
        if root not in unique_roots:
            unique_roots.append(root)
    return unique_roots


@lru_cache(maxsize=16)
def _build_template_index(search_root_keys: tuple[str, ...]) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root_key in search_root_keys:
        root = Path(root_key)
        if not root.is_dir():
            continue
        for template_path in root.glob(f"*{_TEMPLATE_SUFFIX}"):
            template_key = _normalize_template_key(
                template_path.name[: -len(_TEMPLATE_SUFFIX)]
            )
            index.setdefault(template_key, template_path)
    return index


def find_model_jinja_template_path(
    model_key: str,
    *,
    search_roots: Sequence[str | Path] | None = None,
) -> Path | None:
    roots = _default_search_roots() if search_roots is None else [Path(root) for root in search_roots]
    index = _build_template_index(tuple(str(root) for root in roots))
    for candidate in _candidate_template_keys(model_key):
        template_path = index.get(candidate)
        if template_path is not None:
            return template_path
    return None


def build_jinja_prompt_template_override(
    *,
    model_key: str,
    enable_reasoning: bool,
    search_roots: Sequence[str | Path] | None = None,
) -> dict[str, Any] | None:
    template_path = find_model_jinja_template_path(
        model_key,
        search_roots=search_roots,
    )
    if template_path is None:
        return None

    template = template_path.read_text(encoding="utf-8").strip()
    if not template:
        raise ValueError(f"The Jinja template file is empty: {template_path}")
    template = _force_reasoning_mode(template, enable_reasoning=enable_reasoning)

    return {
        "type": "jinja",
        "jinjaPromptTemplate": {
            "template": template,
        },
        "stopStrings": [],
    }


def _force_reasoning_mode(template: str, *, enable_reasoning: bool) -> str:
    forced_value = "true" if enable_reasoning else "false"

    def replace_assignment(match: re.Match[str]) -> str:
        variable_name = match.group(1)
        return f"{{%- set {variable_name} = {forced_value} -%}}"

    rewritten = _FORCED_REASONING_ASSIGNMENT.sub(replace_assignment, template)
    forced_prefix = "\n".join(
        (
            f"{{%- set enable_thinking = {forced_value} -%}}",
            f"{{%- set reasoning = {forced_value} -%}}",
        )
    )
    return f"{forced_prefix}\n{rewritten}"


def infer_reasoning_parsing_from_template(template: str) -> dict[str, Any] | None:
    literals = []
    for match in _QUOTED_LITERAL_PATTERN.finditer(template):
        literal = match.group(1) if match.group(1) is not None else match.group(2)
        try:
            decoded = bytes(literal, "utf-8").decode("unicode_escape")
        except UnicodeDecodeError:
            decoded = literal
        literals.append(decoded)

    for literal in literals:
        if "<|channel>" in literal and "<channel|>" in literal:
            start_string = literal.split("<channel|>", 1)[0].strip()
            if start_string.startswith("<|channel>"):
                return {
                    "enabled": True,
                    "startString": start_string,
                    "endString": "<channel|>",
                }

    for literal in literals:
        if "<think>" in literal and "</think>" in literal:
            return {
                "enabled": True,
                "startString": "<think>",
                "endString": "</think>",
            }

    return None
