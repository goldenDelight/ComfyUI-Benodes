from __future__ import annotations

import csv
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
from comfy.cli_args import args


# Enter the local directory for a Hugging Face-compatible CLIP model in the
# node.  A blank default avoids baking one installation's filesystem layout
# into workflows shared with other ComfyUI installations.
DEFAULT_CLIP_MODEL_PATH = ""
SCORE_SIGNIFICANT_FIGURES = 3


@dataclass
class _LoadedClip:
    model_path: str
    device_name: str
    precision: str
    model: Any
    processor: Any
    device: torch.device


_LOADED_CLIP: _LoadedClip | None = None


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected, but CUDA is not available in this Python environment.")
    return torch.device(device_name)


def _load_clip(model_path: str, device_name: str, precision: str) -> _LoadedClip:
    global _LOADED_CLIP

    resolved = str(Path(model_path).expanduser())
    if _LOADED_CLIP is not None:
        if (
            _LOADED_CLIP.model_path == resolved
            and _LOADED_CLIP.device_name == device_name
            and _LOADED_CLIP.precision == precision
        ):
            return _LOADED_CLIP

    path = Path(resolved)
    if not path.exists():
        raise FileNotFoundError(f"CLIP model path does not exist: {resolved}")

    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError("The embedded ComfyUI Python environment does not have transformers installed.") from exc

    device = _resolve_device(device_name)
    dtype = torch.float16 if precision == "fp16" and device.type == "cuda" else torch.float32

    model = CLIPModel.from_pretrained(
        resolved,
        local_files_only=True,
        dtype=dtype,
    )
    processor = CLIPProcessor.from_pretrained(resolved, local_files_only=True, use_fast=False)
    model.to(device)
    model.eval()

    _LOADED_CLIP = _LoadedClip(
        model_path=resolved,
        device_name=device_name,
        precision=precision,
        model=model,
        processor=processor,
        device=device,
    )
    return _LOADED_CLIP


def _validate_image_batch(images: torch.Tensor) -> None:
    if images.ndim != 4:
        raise ValueError(f"Expected an IMAGE batch shaped [batch, height, width, channels], got {tuple(images.shape)}")


def _image_batch_to_pil(images: torch.Tensor) -> list[Any]:
    _validate_image_batch(images)

    images_cpu = images.detach().float().clamp(0, 1).cpu()
    pil_images = []
    for image in images_cpu:
        image_uint8 = (image.numpy() * 255.0).round().astype("uint8")
        pil_images.append(Image.fromarray(image_uint8, mode="RGB"))
    return pil_images


def _split_prompt_elements(prompt: str) -> list[str]:
    elements = [part.strip() for part in prompt.split(",")]
    return [element for element in elements if element]


def _score_prompt_groups(
    images: torch.Tensor,
    prompt_groups: list[dict[str, Any]],
    model_path: str,
    device_name: str,
    precision: str,
) -> list[dict[str, Any]]:
    flat_elements = []
    for group in prompt_groups:
        group["elements"] = _split_prompt_elements(group["prompt"])
        flat_elements.extend(group["elements"])

    if not flat_elements:
        raise ValueError("No prompt elements were found after splitting prompts on commas.")

    loaded = _load_clip(model_path, device_name, precision)
    pil_images = _image_batch_to_pil(images)

    inputs = loaded.processor(
        text=flat_elements,
        images=pil_images,
        return_tensors="pt",
        padding=True,
    )
    inputs = {key: value.to(loaded.device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = loaded.model(**inputs)
        image_features = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_features = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        score_matrix = (image_features @ text_features.T).float().cpu().tolist()

    offset = 0
    for group in prompt_groups:
        width = len(group["elements"])
        group["scores"] = [
            [float(score) for score in image_scores[offset : offset + width]]
            for image_scores in score_matrix
        ]
        offset += width

    return prompt_groups


def _truncate_significant(value: float, figures: int = SCORE_SIGNIFICANT_FIGURES) -> float:
    if not math.isfinite(value) or value == 0:
        return value

    sign = -1.0 if value < 0 else 1.0
    magnitude = math.floor(math.log10(abs(value)))
    scale = 10 ** (figures - 1 - magnitude)
    return sign * math.trunc(abs(value) * scale) / scale


def _format_score(value: float) -> str:
    return f"{value:.{SCORE_SIGNIFICANT_FIGURES}g}"


def _build_role_result(elements: list[str], scores: list[float]) -> dict[str, Any]:
    element_scores = [
        {
            "element_index": element_index,
            "element": element,
            "score": _truncate_significant(scores[element_index]),
        }
        for element_index, element in enumerate(elements)
    ]
    ranked = sorted(element_scores, key=lambda item: item["score"], reverse=True)
    return {
        "element_scores": element_scores,
        "ranked_element_indices": [item["element_index"] for item in ranked],
    }


def _build_payload(prompt_groups: list[dict[str, Any]], image_count: int) -> dict[str, Any]:
    image_results = []
    for image_index in range(image_count):
        image_results.append(
            {
                "image_index": image_index,
                "prompt_scores": {
                    group["role"]: _build_role_result(group["elements"], group["scores"][image_index])
                    for group in prompt_groups
                },
            }
        )

    return {
        "split_rule": "comma",
        "prompts": {
            group["role"]: {
                "prompt": group["prompt"],
                "prompt_elements": group["elements"],
            }
            for group in prompt_groups
        },
        "images": image_results,
    }


def _format_log(payload: dict[str, Any]) -> str:
    lines = ["CLIP prompt element scores", ""]
    for image in payload["images"]:
        lines.append(f"Image {image['image_index']}")
        for role, role_scores in image["prompt_scores"].items():
            lines.append(f"  {role}")
            for item in role_scores["element_scores"]:
                lines.append(f"    {item['element_index']}: {_format_score(item['score'])}  {item['element']}")
            ranked = ", ".join(str(index) for index in role_scores["ranked_element_indices"])
            lines.append(f"    ranked element indices: {ranked}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _image_payload(payload: dict[str, Any], image_index: int, filename: str) -> dict[str, Any]:
    image = payload["images"][image_index]
    return {
        "filename": filename,
        "split_rule": payload["split_rule"],
        "prompts": payload["prompts"],
        "image_index": image["image_index"],
        "prompt_scores": image["prompt_scores"],
    }


def _csv_headers(payload: dict[str, Any]) -> list[tuple[str, str, int]]:
    headers = []
    for role, prompt in payload["prompts"].items():
        for element_index, element in enumerate(prompt["prompt_elements"]):
            headers.append((f"{role}: {element}", role, element_index))
    return headers


def _format_csv(image_rows: list[dict[str, Any]], payload: dict[str, Any]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    headers = _csv_headers(payload)
    writer.writerow(["image_file", *[header for header, _, _ in headers]])
    for image in image_rows:
        row_scores = []
        for _, role, element_index in headers:
            row_scores.append(_format_score(image["prompt_scores"][role]["element_scores"][element_index]["score"]))
        writer.writerow([image["filename"], *row_scores])
    return output.getvalue().rstrip("\n")


class ClipBatchPromptScores:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "positive_prompt": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "save_images": ("BOOLEAN", {"default": True}),
                "filename_prefix": ("STRING", {"default": "ComfyUI_clip_scores"}),
                "model_path": ("STRING", {"multiline": False, "default": DEFAULT_CLIP_MODEL_PATH}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "precision": (["fp16", "fp32"], {"default": "fp16"}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("scores_text", "scores_json", "scores_csv")
    FUNCTION = "score"
    OUTPUT_NODE = True
    CATEGORY = "analysis/clip"

    def score(
        self,
        images: torch.Tensor,
        positive_prompt: str,
        negative_prompt: str,
        save_images: bool,
        filename_prefix: str,
        model_path: str,
        device: str,
        precision: str,
        prompt: dict[str, Any] | None = None,
        extra_pnginfo: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_prompt = positive_prompt.strip()
        if not clean_prompt:
            raise ValueError("Positive prompt is empty.")

        _validate_image_batch(images)
        prompt_groups = [
            {"role": "positive", "prompt": clean_prompt},
            {"role": "negative", "prompt": negative_prompt.strip()},
        ]
        prompt_groups = [group for group in prompt_groups if group["prompt"]]
        prompt_groups = _score_prompt_groups(images, prompt_groups, model_path, device, precision)
        payload = _build_payload(prompt_groups, len(images))
        text_log = _format_log(payload)

        results = []
        image_rows = []
        if save_images:
            full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
                filename_prefix,
                self.output_dir,
                images[0].shape[1],
                images[0].shape[0],
            )

            for batch_number, image in enumerate(images):
                image_array = 255.0 * image.detach().cpu().numpy()
                img = Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8))

                filename_with_batch_num = filename.replace("%batch_num%", str(batch_number))
                file = f"{filename_with_batch_num}_{counter:05}_.png"
                image_meta = _image_payload(payload, batch_number, file)

                metadata = None
                if not args.disable_metadata:
                    metadata = PngInfo()
                    if prompt is not None:
                        metadata.add_text("prompt", json.dumps(prompt))
                    if extra_pnginfo is not None:
                        for key, value in extra_pnginfo.items():
                            metadata.add_text(key, json.dumps(value))
                    metadata.add_text("clip_element_scores", json.dumps(image_meta, separators=(",", ":")))

                img.save(os.path.join(full_output_folder, file), pnginfo=metadata, compress_level=self.compress_level)
                results.append({"filename": file, "subfolder": subfolder, "type": self.type})
                image_rows.append(image_meta)
                counter += 1
        else:
            image_rows = [
                _image_payload(payload, image_index, f"image_{image_index}")
                for image_index in range(len(images))
            ]

        payload["save_images"] = save_images
        payload["saved_images"] = image_rows if save_images else []
        payload["image_rows"] = image_rows
        json_log = json.dumps(payload, separators=(",", ":"))
        csv_log = _format_csv(image_rows, payload)

        return {
            "ui": {
                "images": results,
            },
            "result": (text_log, json_log, csv_log),
        }


NODE_CLASS_MAPPINGS = {
    "ClipBatchPromptScores": ClipBatchPromptScores,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ClipBatchPromptScores": "CLIP Prompt Element Scores",
}
