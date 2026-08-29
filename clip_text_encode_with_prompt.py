from __future__ import annotations

import random
import re
from pathlib import Path

import comfy.sd
from custom_nodes.ComfyUI_smZNodes.nodes import smZ_CLIPTextEncode


_CHOICE_PATTERN = re.compile(r"\{([^{}]*\|[^{}]*)\}")
_WILDCARD_PATTERN = re.compile(r"__([A-Za-z0-9_./\\-]+)__")


def _has_dynamic_prompt_syntax(text: str) -> bool:
    return bool(_CHOICE_PATTERN.search(text) or _WILDCARD_PATTERN.search(text))


def _find_wildcard_roots() -> list[Path]:
    try:
        from folder_paths import base_path, folder_names_and_paths
    except Exception:
        return []

    roots: list[Path] = []
    candidates = [Path(base_path) / "wildcards"]

    try:
        custom_nodes_path = Path(folder_names_and_paths["custom_nodes"][0][0])
        candidates.extend(
            [
                custom_nodes_path / "comfyui-dynamicprompts" / "wildcards",
                custom_nodes_path / "ComfyUI-Easy-Use" / "wildcards",
                custom_nodes_path / "ComfyUI-Impact-Pack" / "wildcards",
                custom_nodes_path / "was-ns" / "wildcards",
            ]
        )
    except Exception:
        pass

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir() and candidate not in roots:
            roots.append(candidate)
    return roots


def _expand_with_dynamicprompts(text: str) -> str | None:
    if _WILDCARD_PATTERN.search(text):
        return None

    try:
        from dynamicprompts.enums import SamplingMethod
        from dynamicprompts.sampling_context import SamplingContext
        from dynamicprompts.wildcards import WildcardManager
    except Exception:
        return None

    wildcard_manager = WildcardManager(path=None)
    context = SamplingContext(
        wildcard_manager=wildcard_manager,
        default_sampling_method=SamplingMethod.RANDOM,
    )
    try:
        return str(next(context.sample_prompts(text)))
    except Exception:
        return None


def _split_choices(text: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    escaped = False
    for char in text:
        if escaped:
            current.append(char)
            escaped = False
            continue
        if char == "\\":
            escaped = True
            current.append(char)
            continue
        if char == "|":
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def _expand_choices(text: str) -> str:
    while True:
        match = _CHOICE_PATTERN.search(text)
        if not match:
            return text
        choices = [choice for choice in _split_choices(match.group(1)) if choice != ""]
        replacement = random.choice(choices) if choices else ""
        text = text[: match.start()] + replacement + text[match.end() :]


def _read_wildcard(name: str) -> str | None:
    relative = Path(*re.split(r"[\\/]+", name)).with_suffix(".txt")
    for root in _find_wildcard_roots():
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            continue
        if not candidate.exists() or not candidate.is_file():
            continue
        lines = [
            line.strip()
            for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if lines:
            return random.choice(lines)
    return None


def _expand_wildcards(text: str) -> str:
    for _ in range(20):
        changed = False

        def replace(match: re.Match[str]) -> str:
            nonlocal changed
            replacement = _read_wildcard(match.group(1))
            if replacement is None:
                return match.group(0)
            changed = True
            return replacement

        text = _WILDCARD_PATTERN.sub(replace, text)
        if not changed:
            return text
    return text


def _process_prompt_text(text: str) -> str:
    if not isinstance(text, str) or not _has_dynamic_prompt_syntax(text):
        return text
    expanded = _expand_with_dynamicprompts(text)
    if expanded is not None:
        return _expand_choices(_expand_wildcards(expanded))
    return _expand_choices(_expand_wildcards(text))


class BenClipTextEncodeWithPrompt(smZ_CLIPTextEncode):
    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "text")
    FUNCTION = "encode"
    CATEGORY = "conditioning/benodes"

    @classmethod
    def INPUT_TYPES(cls):
        input_types = super().INPUT_TYPES()
        advanced_inputs = {
            "parser",
            "mean_normalization",
            "multi_conditioning",
            "use_old_emphasis_implementation",
            "with_SDXL",
            "ascore",
            "width",
            "height",
            "crop_w",
            "crop_h",
            "target_width",
            "target_height",
            "text_g",
            "text_l",
            "smZ_steps",
        }
        backend_dynamic_prompt_inputs = {"text", "text_g", "text_l"}

        for section in ("required", "optional"):
            for name, spec in input_types.get(section, {}).items():
                if len(spec) < 2 or not isinstance(spec[1], dict):
                    continue
                if name in backend_dynamic_prompt_inputs:
                    spec[1]["dynamicPrompts"] = False
                if name in advanced_inputs:
                    spec[1]["advanced"] = True
        return input_types

    @classmethod
    def IS_CHANGED(cls, text, *args, **kwargs):
        if isinstance(text, str) and _has_dynamic_prompt_syntax(text):
            return float("NaN")
        return text

    def encode(
        self,
        clip: comfy.sd.CLIP,
        text,
        parser,
        mean_normalization,
        multi_conditioning,
        use_old_emphasis_implementation,
        with_SDXL,
        ascore,
        width,
        height,
        crop_w,
        crop_h,
        target_width,
        target_height,
        text_g,
        text_l,
        smZ_steps=1,
    ):
        text = _process_prompt_text(text)
        text_g = _process_prompt_text(text_g)
        text_l = _process_prompt_text(text_l)
        conditioning = super().encode(
            clip,
            text,
            parser,
            mean_normalization,
            multi_conditioning,
            use_old_emphasis_implementation,
            with_SDXL,
            ascore,
            width,
            height,
            crop_w,
            crop_h,
            target_width,
            target_height,
            text_g,
            text_l,
            smZ_steps,
        )
        return (conditioning[0], text)


NODE_CLASS_MAPPINGS = {
    "BenClipTextEncodeWithPrompt": BenClipTextEncodeWithPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BenClipTextEncodeWithPrompt": "Ben CLIP Text Encode++ + Prompt",
}
