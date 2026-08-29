from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .png_metadata import BatchPolishError, parse_png_text_chunks

UE_NODE_TYPES = {
    "Anything Everywhere",
    "Anything Everywhere?",
    "Anything Everywhere3",
    "Prompts Everywhere",
    "Seed Everywhere",
}
RESERVED_ROOT_KEYS = {
    "links",
    "groups",
    "config",
    "extra",
    "version",
    "widget_idx_map",
    "seed_widgets",
    "state",
    "id",
    "revision",
    "last_node_id",
    "last_link_id",
}


@dataclass
class SanitizeStats:
    materialized_links: int = 0
    added_link_rows: int = 0
    removed_ue_nodes: int = 0
    removed_link_rows: int = 0
    cleaned_group_graphs: int = 0

    def merge(self, other: "SanitizeStats") -> None:
        self.materialized_links += other.materialized_links
        self.added_link_rows += other.added_link_rows
        self.removed_ue_nodes += other.removed_ue_nodes
        self.removed_link_rows += other.removed_link_rows
        self.cleaned_group_graphs += other.cleaned_group_graphs


def normalize_workflow_input_path(path_value: str | Path) -> Path:
    if isinstance(path_value, Path):
        return path_value

    text = str(path_value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1]
    text = text.strip()
    if not text:
        raise BatchPolishError("No workflow path was provided")
    return Path(text).expanduser()


def format_sanitize_stats(stats: SanitizeStats) -> str:
    return (
        "materialized_links="
        f"{stats.materialized_links} "
        f"added_link_rows={stats.added_link_rows} "
        f"removed_ue_nodes={stats.removed_ue_nodes} "
        f"removed_link_rows={stats.removed_link_rows} "
        f"cleaned_group_graphs={stats.cleaned_group_graphs}"
    )


def sanitize_workflow_path_to_text(path_value: str | Path, *, pretty: bool = True) -> tuple[str, SanitizeStats]:
    path = normalize_workflow_input_path(path_value)
    if not path.exists():
        raise BatchPolishError(f"Workflow path does not exist: {path}")

    payload = load_workflow_source(path)
    sanitized, stats = sanitize_workflow_document(payload)
    indent = 2 if pretty else None
    json_text = json.dumps(sanitized, indent=indent, ensure_ascii=True)
    return json_text, stats


def load_workflow_source(path: Path) -> Any:
    if path.suffix.lower() == ".png":
        chunks = parse_png_text_chunks(path)
        raw_workflow = chunks.get("workflow") or chunks.get("prompt")
        if not raw_workflow:
            raise BatchPolishError(
                f"{path} does not contain a ComfyUI 'workflow' or 'prompt' metadata block"
            )
        return json.loads(raw_workflow)

    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        recovered = recover_embedded_json(text)
        if recovered is not None:
            return recovered
        raise


def recover_embedded_json(text: str) -> Any | None:
    decoder = json.JSONDecoder()
    markers = ("tEXtworkflow ", "tEXtprompt ", "workflow ", "prompt ")
    for marker in markers:
        marker_index = text.rfind(marker)
        if marker_index < 0:
            continue
        brace_index = text.find("{", marker_index)
        if brace_index < 0:
            continue
        try:
            payload, _ = decoder.raw_decode(text[brace_index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload

    scan_index = 0
    best_candidate: Any | None = None
    while True:
        brace_index = text.find("{", scan_index)
        if brace_index < 0:
            break
        try:
            payload, offset = decoder.raw_decode(text[brace_index:])
        except json.JSONDecodeError:
            scan_index = brace_index + 1
            continue
        if isinstance(payload, dict):
            best_candidate = payload
        scan_index = brace_index + max(offset, 1)
    return best_candidate


def save_workflow_source(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def is_ue_node_type(node_type: Any) -> bool:
    return isinstance(node_type, str) and node_type in UE_NODE_TYPES


def convert_seed_everywhere_prompt_node(node: dict[str, Any]) -> None:
    node["class_type"] = "PrimitiveInt"
    meta = node.get("_meta")
    if isinstance(meta, dict) and meta.get("title") == "Seed Everywhere":
        meta["title"] = "PrimitiveInt"


def convert_seed_everywhere_graph_node(node: dict[str, Any]) -> None:
    node["type"] = "PrimitiveInt"
    if node.get("title") == "Seed Everywhere":
        node["title"] = "PrimitiveInt"
    properties = node.get("properties")
    if isinstance(properties, dict):
        if properties.get("cnr_id") == "cg-use-everywhere":
            properties.pop("cnr_id", None)
        if properties.get("Node name for S&R") == "Seed Everywhere":
            properties["Node name for S&R"] = "PrimitiveInt"


def list_root_node_ids(workflow: Mapping[str, Any]) -> list[str]:
    node_ids: list[str] = []
    for key, value in workflow.items():
        if key in RESERVED_ROOT_KEYS:
            continue
        if key.isdigit() and isinstance(value, Mapping) and "class_type" in value:
            node_ids.append(key)
    return node_ids


def ordered_input_keys(inputs: Mapping[str, Any]) -> list[str]:
    return list(inputs.keys())


def next_link_id(link_rows: list[list[Any]]) -> int:
    max_id = 0
    for row in link_rows:
        if isinstance(row, list) and row:
            try:
                max_id = max(max_id, int(row[0]))
            except (TypeError, ValueError):
                continue
    return max_id + 1


def normalize_link_row(row: list[Any]) -> tuple[Any, ...]:
    return tuple(row[:6])


def link_node_id(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        base = value.split(":", 1)[0]
        if base.lstrip("-").isdigit():
            return int(base)
    return None


def normalize_endpoint_ref(value: Any) -> Any:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return int(value) if value.lstrip("-").isdigit() else value
    return value


def normalize_upstream_graph_ref(value: Any) -> Any:
    normalized = normalize_endpoint_ref(value)
    if isinstance(normalized, str) and ":" in normalized:
        base_id = link_node_id(normalized)
        if base_id is not None:
            return base_id
    return normalized


def graph_uses_index_refs(nodes: list[Any]) -> bool:
    node_ids = [
        int(node["id"])
        for node in nodes
        if isinstance(node, dict) and "id" in node and str(node["id"]).lstrip("-").isdigit()
    ]
    return bool(node_ids) and len(set(node_ids)) != len(node_ids)


def graph_node_ref(node: dict[str, Any], position: int, use_index_refs: bool) -> int | None:
    if use_index_refs:
        index_value = node.get("index")
        if str(index_value).lstrip("-").isdigit():
            return int(index_value)
        return position
    node_id = node.get("id")
    if str(node_id).lstrip("-").isdigit():
        return int(node_id)
    return None


def apply_seed_everywhere_to_widget_seeds(
    workflow: dict[str, Any], seed_value: Any, seed_mode: Any, controller_refs: set[int]
) -> None:
    nodes = workflow.get("nodes")
    seed_widgets = workflow.get("seed_widgets")
    if not isinstance(nodes, list) or not isinstance(seed_widgets, dict):
        return

    node_map = {
        int(node["id"]): node
        for node in nodes
        if isinstance(node, dict) and "id" in node and str(node["id"]).lstrip("-").isdigit()
    }
    for node_key, seed_idx in seed_widgets.items():
        if not str(node_key).lstrip("-").isdigit() or not isinstance(seed_idx, int):
            continue
        node_id = int(node_key)
        if node_id in controller_refs:
            continue
        node = node_map.get(node_id)
        if not isinstance(node, dict):
            continue
        if int(node.get("mode", 0)) != 0:
            continue
        widgets = node.get("widgets_values")
        if not isinstance(widgets, list) or seed_idx < 0 or seed_idx >= len(widgets):
            continue
        widgets[seed_idx] = seed_value
        if seed_idx + 1 < len(widgets):
            next_value = widgets[seed_idx + 1]
            if next_value is None or isinstance(next_value, str):
                widgets[seed_idx + 1] = seed_mode


def prune_disabled_tensorrt_switches(workflow: dict[str, Any], stats: SanitizeStats) -> None:
    nodes = workflow.get("nodes")
    links = workflow.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        return

    node_map = {
        int(node["id"]): node
        for node in nodes
        if isinstance(node, dict) and "id" in node and str(node["id"]).lstrip("-").isdigit()
    }
    link_map = {
        int(row[0]): row
        for row in links
        if isinstance(row, list) and len(row) >= 6 and str(row[0]).lstrip("-").isdigit()
    }

    removed_node_ids: set[int] = set()
    removed_link_ids: set[int] = set()

    for node in nodes:
        if not isinstance(node, dict) or node.get("type") != "Switch any [Crystools]":
            continue
        node_id = node.get("id")
        if not str(node_id).lstrip("-").isdigit():
            continue
        title = str(node.get("title", "")).lower()
        if "tensor rt" not in title and "tensorrt" not in title:
            continue
        widgets = node.get("widgets_values")
        if not (isinstance(widgets, list) and widgets and widgets[0] is False):
            continue
        outputs = node.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            continue
        output_links = outputs[0].get("links")
        if output_links not in (None, []):
            continue

        removed_node_ids.add(int(node_id))
        inputs = node.get("inputs")
        if isinstance(inputs, list):
            for input_slot in inputs:
                if not isinstance(input_slot, dict):
                    continue
                link_id = input_slot.get("link")
                if not isinstance(link_id, int):
                    continue
                removed_link_ids.add(link_id)
                source_row = link_map.get(link_id)
                if not isinstance(source_row, list) or len(source_row) < 6:
                    continue
                source_id = link_node_id(source_row[1])
                source_node = node_map.get(source_id) if source_id is not None else None
                if isinstance(source_node, dict) and source_node.get("type") == "TensorRTLoader":
                    removed_node_ids.add(source_id)

    if not removed_node_ids and not removed_link_ids:
        return

    filtered_nodes = [
        node
        for node in nodes
        if not (
            isinstance(node, dict)
            and str(node.get("id", "")).lstrip("-").isdigit()
            and int(node["id"]) in removed_node_ids
        )
    ]
    filtered_links: list[list[Any]] = []
    removed_rows = 0
    for row in links:
        if not isinstance(row, list) or len(row) < 6:
            removed_rows += 1
            continue
        row_id = row[0] if isinstance(row[0], int) else None
        source_id = link_node_id(row[1])
        target_id = link_node_id(row[3])
        if row_id in removed_link_ids or source_id in removed_node_ids or target_id in removed_node_ids:
            removed_rows += 1
            continue
        filtered_links.append(row)

    workflow["nodes"] = filtered_nodes
    workflow["links"] = filtered_links
    stats.removed_link_rows += removed_rows
    rebuild_graph_output_links(workflow)


def can_sanitize_nested_group_graph(group_graph: dict[str, Any]) -> bool:
    nodes = group_graph.get("nodes")
    if not isinstance(nodes, list):
        return False
    if group_graph.get("external") is not None:
        return False
    return not graph_uses_index_refs(nodes)


def rebuild_graph_output_links(workflow: dict[str, Any]) -> None:
    nodes = workflow.get("nodes")
    links = workflow.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        return

    use_index_refs = graph_uses_index_refs(nodes)
    node_map = {
        node_ref: node
        for position, node in enumerate(nodes)
        if isinstance(node, dict)
        for node_ref in [graph_node_ref(node, position, use_index_refs)]
        if node_ref is not None
    }
    original_null_slots: dict[tuple[int, int], bool] = {}
    for position, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        node_ref = graph_node_ref(node, position, use_index_refs)
        outputs = node.get("outputs")
        if node_ref is None or not isinstance(outputs, list):
            continue
        for slot_index, output_slot in enumerate(outputs):
            if not isinstance(output_slot, dict):
                continue
            original_null_slots[(node_ref, slot_index)] = output_slot.get("links") is None
            output_slot["links"] = []

    for row in links:
        if not isinstance(row, list) or len(row) < 6 or row[0] is None:
            continue
        origin_id = link_node_id(row[1])
        try:
            origin_slot = int(row[2])
        except (TypeError, ValueError):
            continue
        if origin_id is None:
            continue
        origin_node = node_map.get(origin_id)
        if not isinstance(origin_node, dict):
            continue
        outputs = origin_node.get("outputs")
        if not isinstance(outputs, list) or origin_slot < 0 or origin_slot >= len(outputs):
            continue
        output_slot = outputs[origin_slot]
        if not isinstance(output_slot, dict):
            continue
        slot_links = output_slot.get("links")
        if not isinstance(slot_links, list):
            slot_links = []
            output_slot["links"] = slot_links
        slot_links.append(int(row[0]))

    for position, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        outputs = node.get("outputs")
        if not isinstance(outputs, list):
            continue
        node_ref = graph_node_ref(node, position, use_index_refs)
        if node_ref is None:
            continue
        for slot_index, output_slot in enumerate(outputs):
            if not isinstance(output_slot, dict):
                continue
            slot_links = output_slot.get("links")
            if slot_links == [] and original_null_slots.get((node_ref, slot_index), False):
                output_slot["links"] = None


def graph_numeric_node_ids(nodes: list[Any]) -> list[int]:
    return [
        int(node["id"])
        for node in nodes
        if isinstance(node, dict) and str(node.get("id", "")).lstrip("-").isdigit()
    ]


def normalize_graph_xy(value: Any) -> list[float]:
    if isinstance(value, dict):
        x = value.get("0", value.get(0, 0))
        y = value.get("1", value.get(1, 0))
        return [float(x), float(y)]
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return [float(value[0]), float(value[1])]
    return [0.0, 0.0]


def normalize_graph_wh(value: Any) -> list[float]:
    if isinstance(value, dict):
        w = value.get("0", value.get(0, 0))
        h = value.get("1", value.get(1, 0))
        return [float(w), float(h)]
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return [float(value[0]), float(value[1])]
    return [0.0, 0.0]


def wrapper_group_name(node_type: Any) -> str | None:
    if not isinstance(node_type, str) or not node_type.startswith("workflow>"):
        return None
    return node_type.split(">", 1)[1]


def grouped_wrapper_ref_map(value: Any, wrapper_id: int, index_to_node_id: dict[int, int]) -> Any:
    if not isinstance(value, str) or not value.startswith(f"{wrapper_id}:"):
        return value
    suffix = value.split(":", 1)[1]
    if not suffix.lstrip("-").isdigit():
        return value
    return index_to_node_id.get(int(suffix), value)


def remove_wrapper_metadata_entries(workflow: dict[str, Any], wrapper_id: int) -> None:
    for key in ("widget_idx_map", "seed_widgets"):
        mapping = workflow.get(key)
        if isinstance(mapping, dict):
            mapping.pop(str(wrapper_id), None)


def wrapper_output_candidates(
    wrapper_node: dict[str, Any],
    group_nodes_by_index: dict[int, dict[str, Any]],
    index_to_node_id: dict[int, int],
    group_graph: dict[str, Any],
) -> dict[int, tuple[int, int, Any, Any]]:
    wrapper_outputs = wrapper_node.get("outputs")
    if not isinstance(wrapper_outputs, list):
        return {}

    internal_outputs: list[tuple[int, int, int, Any, Any]] = []
    for index, node in group_nodes_by_index.items():
        outputs = node.get("outputs")
        if not isinstance(outputs, list):
            continue
        for output_slot, output in enumerate(outputs):
            if not isinstance(output, dict):
                continue
            internal_outputs.append(
                (
                    index,
                    output_slot,
                    index_to_node_id[index],
                    output.get("name"),
                    output.get("type"),
                )
            )

    mappings: dict[int, tuple[int, int, Any, Any]] = {}
    external = group_graph.get("external")
    if isinstance(external, list):
        for entry in external:
            if not (isinstance(entry, list) and len(entry) >= 3):
                continue
            try:
                internal_index = int(entry[0])
                internal_slot = int(entry[1])
            except (TypeError, ValueError):
                continue
            internal_node = group_nodes_by_index.get(internal_index)
            if not isinstance(internal_node, dict):
                continue
            outputs = internal_node.get("outputs")
            if not isinstance(outputs, list) or internal_slot < 0 or internal_slot >= len(outputs):
                continue
            internal_output = outputs[internal_slot]
            if not isinstance(internal_output, dict):
                continue
            internal_name = internal_output.get("name")
            internal_type = internal_output.get("type")
            exact_slots = [
                slot
                for slot, wrapper_output in enumerate(wrapper_outputs)
                if slot not in mappings
                and isinstance(wrapper_output, dict)
                and wrapper_output.get("type") == internal_type
                and wrapper_output.get("name") == internal_name
            ]
            fallback_slots = [
                slot
                for slot, wrapper_output in enumerate(wrapper_outputs)
                if slot not in mappings
                and isinstance(wrapper_output, dict)
                and wrapper_output.get("type") == entry[2]
            ]
            candidate_slots = exact_slots or fallback_slots
            if len(candidate_slots) == 1:
                mappings[candidate_slots[0]] = (
                    index_to_node_id[internal_index],
                    internal_slot,
                    internal_type,
                    internal_name,
                )

    for slot, wrapper_output in enumerate(wrapper_outputs):
        if slot in mappings or not isinstance(wrapper_output, dict):
            continue
        wrapper_name = wrapper_output.get("name")
        wrapper_type = wrapper_output.get("type")
        exact_matches = [
            (node_id, output_slot, output_type, output_name)
            for _, output_slot, node_id, output_name, output_type in internal_outputs
            if output_type == wrapper_type and output_name == wrapper_name
        ]
        if len(exact_matches) == 1:
            mappings[slot] = exact_matches[0]
            continue
        type_matches = [
            (node_id, output_slot, output_type, output_name)
            for _, output_slot, node_id, output_name, output_type in internal_outputs
            if output_type == wrapper_type
        ]
        if len(type_matches) == 1:
            mappings[slot] = type_matches[0]

    return mappings


def wrapper_input_candidates(
    wrapper_node: dict[str, Any],
    group_nodes_by_index: dict[int, dict[str, Any]],
    index_to_node_id: dict[int, int],
    group_graph: dict[str, Any],
) -> dict[int, tuple[int, int, Any, Any]]:
    wrapper_inputs = wrapper_node.get("inputs")
    if not isinstance(wrapper_inputs, list):
        return {}

    mappings: dict[int, tuple[int, int, Any, Any]] = {}
    for row in group_graph.get("links", []):
        if not (isinstance(row, list) and len(row) >= 6 and row[0] is None):
            continue
        try:
            target_index = int(row[2])
            target_slot = int(row[3])
        except (TypeError, ValueError):
            continue
        target_node = group_nodes_by_index.get(target_index)
        if not isinstance(target_node, dict):
            continue
        inputs = target_node.get("inputs")
        if not isinstance(inputs, list) or target_slot < 0 or target_slot >= len(inputs):
            continue
        target_input = inputs[target_slot]
        if not isinstance(target_input, dict):
            continue
        target_name = target_input.get("name")
        target_type = target_input.get("type")
        exact_slots = [
            slot
            for slot, wrapper_input in enumerate(wrapper_inputs)
            if slot not in mappings
            and isinstance(wrapper_input, dict)
            and wrapper_input.get("type") == target_type
            and wrapper_input.get("name") == target_name
        ]
        type_slots = [
            slot
            for slot, wrapper_input in enumerate(wrapper_inputs)
            if slot not in mappings
            and isinstance(wrapper_input, dict)
            and wrapper_input.get("type") == target_type
        ]
        candidate_slots = exact_slots or type_slots
        if len(candidate_slots) == 1:
            mappings[candidate_slots[0]] = (
                index_to_node_id[target_index],
                target_slot,
                row[5],
                target_name,
            )
    return mappings


def resolve_wrapper_output_mapping(
    wrapper_node: dict[str, Any],
    output_mappings: dict[int, tuple[int, int, Any, Any]],
    requested_slot: Any,
    link_type: Any,
) -> tuple[int, int] | None:
    try:
        slot = int(requested_slot)
    except (TypeError, ValueError):
        slot = None
    if slot is not None:
        mapped = output_mappings.get(slot)
        if mapped is not None and mapped[2] == link_type:
            return mapped[0], mapped[1]

    wrapper_outputs = wrapper_node.get("outputs")
    if isinstance(wrapper_outputs, list):
        exact_name_matches = [
            (node_id, output_slot)
            for wrapper_slot, (node_id, output_slot, output_type, output_name) in output_mappings.items()
            if output_type == link_type
            and 0 <= wrapper_slot < len(wrapper_outputs)
            and isinstance(wrapper_outputs[wrapper_slot], dict)
            and wrapper_outputs[wrapper_slot].get("name") == link_type
            and output_name == link_type
        ]
        if len(exact_name_matches) == 1:
            return exact_name_matches[0]

    type_matches = [
        (node_id, output_slot)
        for node_id, output_slot, output_type, _ in output_mappings.values()
        if output_type == link_type
    ]
    unique_type_matches = list(dict.fromkeys(type_matches))
    if len(unique_type_matches) == 1:
        return unique_type_matches[0]
    return None


def rewrite_group_wrapper_ue_links(
    ue_links: list[Any],
    wrapper_id: int,
    wrapper_node: dict[str, Any],
    index_to_node_id: dict[int, int],
    output_mappings: dict[int, tuple[int, int, Any, Any]],
    input_mappings: dict[int, tuple[int, int, Any, Any]],
) -> bool:
    changed = False
    for ue_link in ue_links:
        if not isinstance(ue_link, dict):
            continue
        for field in ("upstream", "downstream", "controller"):
            original = ue_link.get(field)
            replaced = grouped_wrapper_ref_map(original, wrapper_id, index_to_node_id)
            if replaced != original:
                ue_link[field] = replaced
                changed = True

        if ue_link.get("upstream") == wrapper_id:
            resolved = resolve_wrapper_output_mapping(
                wrapper_node,
                output_mappings,
                ue_link.get("upstream_slot"),
                ue_link.get("type"),
            )
            if resolved is None:
                return False
            ue_link["upstream"] = resolved[0]
            ue_link["upstream_slot"] = resolved[1]
            changed = True

        if ue_link.get("downstream") == wrapper_id:
            try:
                requested_slot = int(ue_link.get("downstream_slot"))
            except (TypeError, ValueError):
                return False
            resolved = input_mappings.get(requested_slot)
            if resolved is None:
                return False
            ue_link["downstream"] = resolved[0]
            ue_link["downstream_slot"] = resolved[1]
            changed = True

        controller = ue_link.get("controller")
        if controller == wrapper_id:
            resolved = resolve_wrapper_output_mapping(
                wrapper_node,
                output_mappings,
                ue_link.get("upstream_slot"),
                ue_link.get("type"),
            )
            if resolved is None:
                return False
            ue_link["controller"] = resolved[0]
            changed = True

    return changed or True


def expand_old_group_nodes(workflow: dict[str, Any]) -> None:
    nodes = workflow.get("nodes")
    extra = workflow.get("extra")
    if not isinstance(nodes, list) or not isinstance(extra, dict):
        return
    group_nodes = extra.get("groupNodes")
    if not isinstance(group_nodes, dict):
        return

    link_rows = workflow.get("links")
    if not isinstance(link_rows, list):
        return

    ue_links = extra.get("ue_links")
    if not isinstance(ue_links, list):
        ue_links = []
        extra["ue_links"] = ue_links

    next_node_id = max(graph_numeric_node_ids(nodes), default=0) + 1
    next_link = next_link_id([list(row) for row in link_rows if isinstance(row, list)])
    wrapper_nodes = [
        node
        for node in list(nodes)
        if isinstance(node, dict) and wrapper_group_name(node.get("type")) in group_nodes
    ]

    for wrapper_node in wrapper_nodes:
        wrapper_id = wrapper_node.get("id")
        if not str(wrapper_id).lstrip("-").isdigit():
            continue
        wrapper_id = int(wrapper_id)
        group_name = wrapper_group_name(wrapper_node.get("type"))
        group_graph = group_nodes.get(group_name) if group_name is not None else None
        if not isinstance(group_graph, dict):
            continue

        internal_nodes = group_graph.get("nodes")
        if not isinstance(internal_nodes, list):
            continue

        group_nodes_by_index = {
            int(node["index"]): node
            for node in internal_nodes
            if isinstance(node, dict) and str(node.get("index", "")).lstrip("-").isdigit()
        }
        if not group_nodes_by_index:
            continue

        wrapper_pos = normalize_graph_xy(wrapper_node.get("pos"))
        internal_positions = [normalize_graph_xy(node.get("pos")) for node in group_nodes_by_index.values()]
        min_x = min((pos[0] for pos in internal_positions), default=wrapper_pos[0])
        min_y = min((pos[1] for pos in internal_positions), default=wrapper_pos[1])
        offset_x = wrapper_pos[0] - min_x
        offset_y = wrapper_pos[1] - min_y

        index_to_node_id: dict[int, int] = {}
        expanded_nodes: list[dict[str, Any]] = []
        for index in sorted(group_nodes_by_index):
            original = group_nodes_by_index[index]
            new_node = json.loads(json.dumps(original))
            new_node["id"] = next_node_id
            next_node_id += 1
            pos = normalize_graph_xy(new_node.get("pos"))
            size = normalize_graph_wh(new_node.get("size"))
            new_node["pos"] = [pos[0] + offset_x, pos[1] + offset_y]
            if size != [0.0, 0.0]:
                new_node["size"] = size
            new_node.pop("index", None)
            index_to_node_id[index] = new_node["id"]
            expanded_nodes.append(new_node)

        output_mappings = wrapper_output_candidates(
            wrapper_node, group_nodes_by_index, index_to_node_id, group_graph
        )
        input_mappings = wrapper_input_candidates(
            wrapper_node, group_nodes_by_index, index_to_node_id, group_graph
        )

        updated_links: list[list[Any]] = []
        success = True
        for raw_row in link_rows:
            if not isinstance(raw_row, list):
                updated_links.append(raw_row)
                continue
            row = list(raw_row)
            row[1] = grouped_wrapper_ref_map(row[1], wrapper_id, index_to_node_id)
            row[3] = grouped_wrapper_ref_map(row[3], wrapper_id, index_to_node_id)

            if row[1] == wrapper_id:
                resolved = resolve_wrapper_output_mapping(wrapper_node, output_mappings, row[2], row[5])
                if resolved is None:
                    success = False
                    break
                row[1], row[2] = resolved
            if row[3] == wrapper_id:
                try:
                    target_slot = int(row[4])
                except (TypeError, ValueError):
                    success = False
                    break
                resolved = input_mappings.get(target_slot)
                if resolved is None:
                    continue
                row[3], row[4] = resolved[0], resolved[1]
            updated_links.append(row)

        if not success:
            continue

        if not rewrite_group_wrapper_ue_links(
            ue_links,
            wrapper_id,
            wrapper_node,
            index_to_node_id,
            output_mappings,
            input_mappings,
        ):
            continue

        for row in group_graph.get("links", []):
            if not (isinstance(row, list) and len(row) >= 6):
                continue
            if row[0] is None:
                continue
            try:
                origin_index = int(row[0])
                origin_slot = int(row[1])
                target_index = int(row[2])
                target_slot = int(row[3])
            except (TypeError, ValueError):
                continue
            if origin_index not in index_to_node_id or target_index not in index_to_node_id:
                continue
            updated_links.append(
                [
                    next_link,
                    index_to_node_id[origin_index],
                    origin_slot,
                    index_to_node_id[target_index],
                    target_slot,
                    row[5],
                ]
            )
            next_link += 1

        nodes[:] = [node for node in nodes if not (isinstance(node, dict) and node.get("id") == wrapper_id)]
        nodes.extend(expanded_nodes)
        link_rows[:] = updated_links
        group_nodes.pop(group_name, None)
        remove_wrapper_metadata_entries(workflow, wrapper_id)

    if not group_nodes:
        extra.pop("groupNodes", None)
    numeric_ids = graph_numeric_node_ids(nodes)
    if numeric_ids:
        workflow["last_node_id"] = max(numeric_ids)
    link_ids = [
        int(row[0])
        for row in link_rows
        if isinstance(row, list) and len(row) >= 1 and str(row[0]).lstrip("-").isdigit()
    ]
    if link_ids:
        workflow["last_link_id"] = max(link_ids)


def sanitize_workflow_document(payload: Any) -> tuple[Any, SanitizeStats]:
    if isinstance(payload, dict) and list_root_node_ids(payload):
        return sanitize_prompt_workflow(payload), sanitize_prompt_workflow.stats  # type: ignore[attr-defined]
    if isinstance(payload, dict) and isinstance(payload.get("nodes"), list):
        return sanitize_graph_workflow(payload), sanitize_graph_workflow.stats  # type: ignore[attr-defined]
    raise BatchPolishError("Unsupported workflow shape for sanitization")


def sanitize_prompt_workflow(workflow: dict[str, Any]) -> dict[str, Any]:
    stats = SanitizeStats()
    extra = workflow.setdefault("extra", {})
    ue_links = list(extra.get("ue_links") or [])
    link_rows = [list(row) for row in workflow.get("links", [])]
    existing_rows = {normalize_link_row(row) for row in link_rows if len(row) >= 6}
    existing_ids = {int(row[0]) for row in link_rows if len(row) >= 1 and str(row[0]).isdigit()}
    preferred_ids = [
        int(link_id)
        for link_id in extra.get("links_added_by_ue", [])
        if str(link_id).isdigit() and int(link_id) not in existing_ids
    ]
    next_id = next_link_id(link_rows)

    for ue_link in ue_links:
        downstream_id = str(ue_link["downstream"])
        downstream = workflow.get(downstream_id)
        if not isinstance(downstream, dict):
            continue
        inputs = downstream.setdefault("inputs", {})
        if not isinstance(inputs, dict):
            continue
        input_keys = ordered_input_keys(inputs)
        slot = int(ue_link["downstream_slot"])
        if slot < 0 or slot >= len(input_keys):
            continue
        input_key = input_keys[slot]
        desired_ref = [str(ue_link["upstream"]), int(ue_link["upstream_slot"])]
        if inputs.get(input_key) != desired_ref:
            inputs[input_key] = desired_ref
            stats.materialized_links += 1

        candidate_row = [
            None,
            int(ue_link["upstream"]),
            int(ue_link["upstream_slot"]),
            int(ue_link["downstream"]),
            int(ue_link["downstream_slot"]),
            ue_link["type"],
        ]
        normalized = normalize_link_row(candidate_row)
        if normalized not in existing_rows:
            link_id = preferred_ids.pop(0) if preferred_ids else next_id
            next_id = max(next_id, link_id + 1)
            candidate_row[0] = link_id
            link_rows.append(candidate_row)
            existing_rows.add(normalized)
            stats.added_link_rows += 1

    retained_seed_ids = {
        int(ue_link["upstream"])
        for ue_link in ue_links
        if str(ue_link.get("upstream", "")).isdigit()
        and is_ue_node_type(workflow.get(str(ue_link["upstream"]), {}).get("class_type"))
    }
    for node_id in retained_seed_ids:
        node = workflow.get(str(node_id))
        if isinstance(node, dict) and node.get("class_type") == "Seed Everywhere":
            convert_seed_everywhere_prompt_node(node)

    removed_ids = {
        int(node_id)
        for node_id in list_root_node_ids(workflow)
        if is_ue_node_type(workflow[node_id].get("class_type")) and int(node_id) not in retained_seed_ids
    }
    for node_id in list(removed_ids):
        workflow.pop(str(node_id), None)
    stats.removed_ue_nodes += len(removed_ids)

    cleaned_links: list[list[Any]] = []
    seen_endpoints: set[tuple[Any, ...]] = set()
    for row in link_rows:
        if len(row) < 6:
            stats.removed_link_rows += 1
            continue
        try:
            origin_id = int(row[1])
            target_id = int(row[3])
        except (TypeError, ValueError):
            stats.removed_link_rows += 1
            continue
        if origin_id in removed_ids or target_id in removed_ids:
            stats.removed_link_rows += 1
            continue
        endpoint = normalize_link_row([None, row[1], row[2], row[3], row[4], row[5]])
        if endpoint in seen_endpoints:
            stats.removed_link_rows += 1
            continue
        seen_endpoints.add(endpoint)
        cleaned_links.append(row)
    workflow["links"] = cleaned_links

    extra.pop("ue_links", None)
    extra.pop("links_added_by_ue", None)

    group_nodes = extra.get("groupNodes")
    if isinstance(group_nodes, dict):
        for group_graph in group_nodes.values():
            if not isinstance(group_graph, dict) or not can_sanitize_nested_group_graph(group_graph):
                continue
            sanitize_graph_workflow(group_graph)
            stats.merge(sanitize_graph_workflow.stats)  # type: ignore[attr-defined]
            stats.cleaned_group_graphs += 1

    sanitize_prompt_workflow.stats = stats  # type: ignore[attr-defined]
    return workflow


def sanitize_graph_workflow(workflow: dict[str, Any]) -> dict[str, Any]:
    stats = SanitizeStats()
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        sanitize_graph_workflow.stats = stats  # type: ignore[attr-defined]
        return workflow

    expand_old_group_nodes(workflow)
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        sanitize_graph_workflow.stats = stats  # type: ignore[attr-defined]
        return workflow

    use_index_refs = graph_uses_index_refs(nodes)
    node_map = {
        node_ref: node
        for position, node in enumerate(nodes)
        if isinstance(node, dict)
        for node_ref in [graph_node_ref(node, position, use_index_refs)]
        if node_ref is not None
    }
    extra = workflow.setdefault("extra", {})
    ue_links = list(extra.get("ue_links") or [])
    link_rows = [list(row) for row in workflow.get("links", [])]
    existing_rows = {normalize_link_row(row) for row in link_rows if len(row) >= 6}
    preferred_ids = [
        int(link_id)
        for link_id in extra.get("links_added_by_ue", [])
        if str(link_id).isdigit()
    ]
    preferred_id_set = set(preferred_ids)
    next_id = next_link_id(link_rows)

    for ue_link in ue_links:
        downstream_ref = normalize_endpoint_ref(ue_link["downstream"])
        upstream_ref = normalize_upstream_graph_ref(ue_link["upstream"])
        downstream_node_id = link_node_id(downstream_ref)
        desired_origin = upstream_ref
        desired_origin_slot = int(ue_link["upstream_slot"])
        slot = int(ue_link["downstream_slot"])

        input_slot = None
        current_link = None
        if isinstance(downstream_node_id, int):
            downstream = node_map.get(downstream_node_id)
            if isinstance(downstream, dict):
                inputs = downstream.get("inputs")
                if isinstance(inputs, list) and 0 <= slot < len(inputs):
                    candidate_input_slot = inputs[slot]
                    if isinstance(candidate_input_slot, dict):
                        input_slot = candidate_input_slot
                        current_link = input_slot.get("link")

        matching_links: list[int] = []
        for row in link_rows:
            if len(row) < 6 or row[0] is None:
                continue
            if (
                normalize_endpoint_ref(row[1]) == upstream_ref
                and int(row[2]) == desired_origin_slot
                and normalize_endpoint_ref(row[3]) == downstream_ref
                and int(row[4]) == slot
                and row[5] == ue_link["type"]
            ):
                matching_links.append(int(row[0]))

        selected_link = None
        if isinstance(current_link, int) and current_link in matching_links:
            selected_link = current_link
        elif matching_links:
            preferred_match = next((link_id for link_id in matching_links if link_id in preferred_id_set), None)
            selected_link = preferred_match if preferred_match is not None else matching_links[0]

        if input_slot is not None and current_link != selected_link and selected_link is not None:
            input_slot["link"] = selected_link
            stats.materialized_links += 1

        candidate_row = [
            None,
            upstream_ref,
            desired_origin_slot,
            downstream_ref,
            slot,
            ue_link["type"],
        ]
        normalized = normalize_link_row(candidate_row)
        if selected_link is None and normalized not in existing_rows:
            link_id = preferred_ids.pop(0) if preferred_ids else next_id
            next_id = max(next_id, link_id + 1)
            candidate_row[0] = link_id
            link_rows.append(candidate_row)
            if input_slot is not None:
                input_slot["link"] = link_id
            existing_rows.add(normalized)
            stats.added_link_rows += 1
            if input_slot is not None:
                stats.materialized_links += 1

    retained_seed_ids = {
        int(ue_link["upstream"])
        for ue_link in ue_links
        if str(ue_link.get("upstream", "")).isdigit()
        and is_ue_node_type(node_map.get(int(ue_link["upstream"]), {}).get("type"))
    }
    retained_seed_ids.update(
        origin_id
        for row in link_rows
        if len(row) >= 6
        for origin_id in [link_node_id(row[1])]
        if origin_id is not None and node_map.get(origin_id, {}).get("type") == "Seed Everywhere"
    )
    for node_id in retained_seed_ids:
        node = node_map.get(node_id)
        if isinstance(node, dict) and node.get("type") == "Seed Everywhere":
            convert_seed_everywhere_graph_node(node)

    removed_ids: set[int] = set()
    for position, node in enumerate(nodes):
        if not isinstance(node, dict) or not is_ue_node_type(node.get("type")):
            continue
        node_ref = graph_node_ref(node, position, use_index_refs)
        if node_ref is None or node_ref in retained_seed_ids:
            continue
        removed_ids.add(node_ref)
    workflow["nodes"] = [
        node
        for position, node in enumerate(nodes)
        if not (
            isinstance(node, dict)
            and (graph_node_ref(node, position, use_index_refs) in removed_ids)
        )
    ]
    stats.removed_ue_nodes += len(removed_ids)

    cleaned_links: list[list[Any]] = []
    target_link_ids = {
        int(input_slot["link"])
        for node in workflow["nodes"]
        if isinstance(node, dict) and isinstance(node.get("inputs"), list)
        for input_slot in node["inputs"]
        if isinstance(input_slot, dict) and isinstance(input_slot.get("link"), int)
    }
    kept_endpoint_ids: dict[tuple[Any, ...], int] = {}
    for row in link_rows:
        if len(row) < 6:
            stats.removed_link_rows += 1
            continue
        origin_id = link_node_id(row[1])
        target_id = link_node_id(row[3])
        if origin_id is None or target_id is None:
            stats.removed_link_rows += 1
            continue
        if origin_id in removed_ids or target_id in removed_ids:
            stats.removed_link_rows += 1
            continue
        endpoint = normalize_link_row([None, row[1], row[2], row[3], row[4], row[5]])
        link_id = row[0]
        if endpoint in kept_endpoint_ids:
            kept_id = kept_endpoint_ids[endpoint]
            if isinstance(link_id, int) and link_id in target_link_ids and kept_id not in target_link_ids:
                cleaned_links = [existing for existing in cleaned_links if existing[0] != kept_id]
                kept_endpoint_ids[endpoint] = link_id
            else:
                stats.removed_link_rows += 1
                continue
        else:
            kept_endpoint_ids[endpoint] = link_id
        cleaned_links.append(row)
    workflow["links"] = cleaned_links

    extra.pop("ue_links", None)
    extra.pop("links_added_by_ue", None)

    if retained_seed_ids:
        retained_seed_node = node_map.get(next(iter(retained_seed_ids)))
        if isinstance(retained_seed_node, dict):
            widgets = retained_seed_node.get("widgets_values")
            if isinstance(widgets, list) and widgets:
                seed_value = widgets[0]
                seed_mode = widgets[1] if len(widgets) > 1 else None
                apply_seed_everywhere_to_widget_seeds(
                    workflow,
                    seed_value=seed_value,
                    seed_mode=seed_mode,
                    controller_refs=retained_seed_ids,
                )

    group_nodes = extra.get("groupNodes")
    if isinstance(group_nodes, dict):
        for group_graph in group_nodes.values():
            if not isinstance(group_graph, dict) or not can_sanitize_nested_group_graph(group_graph):
                continue
            sanitize_graph_workflow(group_graph)
            stats.merge(sanitize_graph_workflow.stats)  # type: ignore[attr-defined]
            stats.cleaned_group_graphs += 1

    prune_disabled_tensorrt_switches(workflow, stats)
    rebuild_graph_output_links(workflow)

    sanitize_graph_workflow.stats = stats  # type: ignore[attr-defined]
    return workflow


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize cg-use-everywhere links into normal workflow links and strip UE nodes."
    )
    parser.add_argument("input_path", type=Path, help="Workflow JSON or PNG with embedded workflow metadata")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path. Default: alongside input with _sanitized.json suffix.",
    )
    return parser.parse_args(argv)


def default_output_path(input_path: Path) -> Path:
    if input_path.suffix.lower() == ".json":
        return input_path.with_name(f"{input_path.stem}_sanitized.json")
    return input_path.with_name(f"{input_path.stem}_sanitized.json")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = load_workflow_source(args.input_path)
    sanitized, stats = sanitize_workflow_document(payload)
    output_path = args.output or default_output_path(args.input_path)
    save_workflow_source(output_path, sanitized)
    print(f"saved: {output_path}")
    print(
        "materialized_links="
        f"{stats.materialized_links} "
        f"added_link_rows={stats.added_link_rows} "
        f"removed_ue_nodes={stats.removed_ue_nodes} "
        f"removed_link_rows={stats.removed_link_rows} "
        f"cleaned_group_graphs={stats.cleaned_group_graphs}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
