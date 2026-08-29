from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

REROUTE_CLASSES = {"ReroutePrimitive|pysssss", "Reroute"}
SAMPLER_HINTS = ("KSampler", "SamplerCustom")
TERMINAL_TEXT_KEYS = ("text", "string", "value")


@dataclass(frozen=True)
class PromptPatchTarget:
    node_id: int
    prompt_input_name: str
    workflow_widget_name: str


def patch_prompt_and_extra_pnginfo(
    prompt: Any,
    extra_pnginfo: Any,
    *,
    target_node_id: int = -1,
    resolved_text: str,
    prompt_input_name: str = "text",
    workflow_widget_name: str = "text",
    workflow_widget_index: int = -1,
    prompt_role: str = "positive",
    sampler_node_id: int = -1,
) -> tuple[Any, Any]:
    prompt_copy = deepcopy(prompt) if prompt is not None else None
    extra_pnginfo_copy = deepcopy(extra_pnginfo) if extra_pnginfo is not None else None

    auto_target: PromptPatchTarget | None = None
    if target_node_id >= 0:
        auto_target = PromptPatchTarget(
            node_id=target_node_id,
            prompt_input_name=prompt_input_name.strip() or "text",
            workflow_widget_name=workflow_widget_name.strip() or prompt_input_name.strip() or "text",
        )
    else:
        auto_target = detect_prompt_patch_target(
            prompt_copy,
            prompt_role=prompt_role,
            sampler_node_id=sampler_node_id,
        )
        if auto_target is None:
            raise RuntimeError(
                "Could not auto-detect the active prompt text source from the sampler path; "
                "set target_node_id manually for this graph."
            )

    if auto_target.prompt_input_name:
        patch_prompt_document(
            prompt_copy,
            target_node_id=auto_target.node_id,
            input_name=auto_target.prompt_input_name,
            resolved_text=resolved_text,
        )
    if auto_target.workflow_widget_name or workflow_widget_index >= 0:
        patch_workflow_document(
            extra_pnginfo_copy,
            target_node_id=auto_target.node_id,
            widget_name=auto_target.workflow_widget_name,
            resolved_text=resolved_text,
            widget_index=workflow_widget_index,
        )

    return prompt_copy, extra_pnginfo_copy


def patch_prompt_document(
    prompt: Any,
    *,
    target_node_id: int,
    input_name: str,
    resolved_text: str,
) -> bool:
    if not isinstance(prompt, dict):
        return False

    node = prompt.get(str(target_node_id))
    if not isinstance(node, dict):
        return False

    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
        inputs = {}
        node["inputs"] = inputs
    inputs[input_name] = resolved_text
    return True


def patch_workflow_document(
    extra_pnginfo: Any,
    *,
    target_node_id: int,
    widget_name: str,
    resolved_text: str,
    widget_index: int = -1,
) -> bool:
    if not isinstance(extra_pnginfo, dict):
        return False

    workflow = extra_pnginfo.get("workflow")
    if not isinstance(workflow, dict):
        return False

    prompt_style_node = workflow.get(str(target_node_id))
    if isinstance(prompt_style_node, dict):
        inputs = prompt_style_node.get("inputs")
        if not isinstance(inputs, dict):
            inputs = {}
            prompt_style_node["inputs"] = inputs
        if widget_name:
            inputs[widget_name] = resolved_text
            return True

    node = find_graph_workflow_node(workflow, target_node_id)
    if not isinstance(node, dict):
        return False

    resolved_index = resolve_workflow_widget_index(
        workflow,
        node,
        target_node_id=target_node_id,
        widget_name=widget_name,
        fallback_index=widget_index,
    )
    if resolved_index is None:
        return False

    widgets_values = node.get("widgets_values")
    if not isinstance(widgets_values, list):
        widgets_values = []
        node["widgets_values"] = widgets_values

    while len(widgets_values) <= resolved_index:
        widgets_values.append("")
    widgets_values[resolved_index] = resolved_text
    return True


def find_graph_workflow_node(workflow: dict[str, Any], target_node_id: int) -> dict[str, Any] | None:
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        return None

    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_id = node.get("id")
        if str(node_id).lstrip("-").isdigit() and int(node_id) == target_node_id:
            return node
    return None


def resolve_workflow_widget_index(
    workflow: dict[str, Any],
    node: dict[str, Any],
    *,
    target_node_id: int,
    widget_name: str,
    fallback_index: int = -1,
) -> int | None:
    widget_idx_map = workflow.get("widget_idx_map")
    if isinstance(widget_idx_map, dict):
        node_map = widget_idx_map.get(str(target_node_id))
        if isinstance(node_map, dict):
            mapped_index = node_map.get(widget_name)
            if isinstance(mapped_index, int) and mapped_index >= 0:
                return mapped_index

    inferred_index = infer_widget_index_from_inputs(node, widget_name)
    if inferred_index is not None:
        return inferred_index

    widgets_values = node.get("widgets_values")
    if widget_name == "text" and isinstance(widgets_values, list) and len(widgets_values) == 1:
        return 0

    if fallback_index >= 0:
        return fallback_index
    return None


def infer_widget_index_from_inputs(node: dict[str, Any], widget_name: str) -> int | None:
    inputs = node.get("inputs")
    if not isinstance(inputs, list) or not widget_name:
        return None

    widget_slot_index = 0
    for input_slot in inputs:
        if not isinstance(input_slot, dict):
            continue
        widget = input_slot.get("widget")
        if not isinstance(widget, dict):
            continue
        current_name = widget.get("name")
        if current_name == widget_name:
            return widget_slot_index
        widget_slot_index += 1
    return None


def is_ref(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) >= 1
        and isinstance(value[0], (str, int))
    )


def ref_node_id(value: Any) -> str | None:
    if not is_ref(value):
        return None
    return str(value[0])


def get_prompt_node(prompt: dict[str, Any], ref: Any) -> tuple[str, dict[str, Any]] | None:
    node_id = ref_node_id(ref)
    if node_id is None:
        return None
    node = prompt.get(node_id)
    if not isinstance(node, dict):
        return None
    return node_id, node


def first_connected_input(inputs: dict[str, Any], preferred_keys: tuple[str, ...] = ()) -> Any | None:
    for key in preferred_keys:
        value = inputs.get(key)
        if is_ref(value):
            return value
    for value in inputs.values():
        if is_ref(value):
            return value
    return None


def find_sampler_node(prompt: dict[str, Any], sampler_node_id: int = -1) -> tuple[str, dict[str, Any]] | None:
    if sampler_node_id >= 0:
        node = prompt.get(str(sampler_node_id))
        if isinstance(node, dict):
            return str(sampler_node_id), node
        return None

    candidates: list[tuple[int, int, str, dict[str, Any]]] = []
    for node_id, node in prompt.items():
        if not isinstance(node, dict):
            continue
        node_class = str(node.get("class_type", ""))
        if not any(hint in node_class for hint in SAMPLER_HINTS):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        if not {"positive", "negative", "model"}.issubset(inputs):
            continue
        priority = 1 if node_class in {"KSampler", "KSampler (Efficient)", "KSamplerAdvanced"} else 2
        try:
            numeric_id = int(node_id)
        except ValueError:
            numeric_id = 1 << 30
        candidates.append((priority, numeric_id, node_id, node))

    if not candidates:
        return None
    candidates.sort()
    _, _, node_id, node = candidates[0]
    return node_id, node


def detect_prompt_patch_target(
    prompt: Any,
    *,
    prompt_role: str = "positive",
    sampler_node_id: int = -1,
) -> PromptPatchTarget | None:
    if not isinstance(prompt, dict):
        return None

    sampler_entry = find_sampler_node(prompt, sampler_node_id=sampler_node_id)
    if sampler_entry is None:
        return None
    _, sampler_node = sampler_entry

    inputs = sampler_node.get("inputs", {})
    if not isinstance(inputs, dict):
        return None

    current_ref = inputs.get(prompt_role)
    if not is_ref(current_ref):
        return None

    visited: set[str] = set()
    while is_ref(current_ref):
        current_entry = get_prompt_node(prompt, current_ref)
        if current_entry is None:
            return None
        current_node_id, current_node = current_entry
        if current_node_id in visited:
            return None
        visited.add(current_node_id)

        current_inputs = current_node.get("inputs", {})
        if not isinstance(current_inputs, dict):
            return None

        direct_target = detect_direct_text_target(current_node_id, current_inputs)
        if direct_target is not None:
            return direct_target

        node_class = str(current_node.get("class_type", ""))
        if node_class in REROUTE_CLASSES:
            next_ref = first_connected_input(current_inputs, ("value", "text", "string"))
        else:
            next_ref = current_inputs.get("text")
            if not is_ref(next_ref):
                next_ref = first_connected_input(current_inputs, ("text", "string", "value"))

        if not is_ref(next_ref):
            return None
        current_ref = next_ref

    return None


def detect_direct_text_target(node_id: str, inputs: dict[str, Any]) -> PromptPatchTarget | None:
    for key in TERMINAL_TEXT_KEYS:
        value = inputs.get(key)
        if value is None or is_ref(value):
            continue
        return PromptPatchTarget(
            node_id=int(node_id),
            prompt_input_name=key,
            workflow_widget_name=key,
        )
    return None
