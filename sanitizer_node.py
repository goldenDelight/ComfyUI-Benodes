from __future__ import annotations

import hashlib
import os

import folder_paths

from .workflow_sanitize_impl import (
    BatchPolishError,
    format_sanitize_stats,
    sanitize_workflow_path_to_text,
)


class SterilizeWorkflowJsonFromFile:
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple[str, dict[str, object]]]]:
        input_dir = folder_paths.get_input_directory()
        files = [
            f
            for f in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, f)) and f.lower().endswith(".png")
        ]
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),
            },
            "optional": {
                "pretty_json": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("sanitized_json", "stats")
    FUNCTION = "sterilize"
    CATEGORY = "benodes"
    SEARCH_ALIASES = ["sanitizer", "sanitize workflow", "png workflow", "workflow png"]

    def sterilize(self, image: str, pretty_json: bool = True) -> tuple[str, str]:
        try:
            image_path = folder_paths.get_annotated_filepath(image)
            json_text, stats = sanitize_workflow_path_to_text(image_path, pretty=pretty_json)
        except BatchPolishError:
            raise
        except Exception as exc:
            raise BatchPolishError(f"Workflow sterilization failed for {image!r}: {exc}") from exc
        return json_text, format_sanitize_stats(stats)

    @classmethod
    def IS_CHANGED(cls, image: str, pretty_json: bool = True) -> str:
        image_path = folder_paths.get_annotated_filepath(image)
        digest = hashlib.sha256()
        with open(image_path, "rb") as handle:
            digest.update(handle.read())
        digest.update(b"\x01" if pretty_json else b"\x00")
        return digest.hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, image: str, pretty_json: bool = True) -> bool | str:
        if not folder_paths.exists_annotated_filepath(image):
            return f"Invalid image file: {image}"
        if not image.lower().endswith(".png"):
            return f"Expected a PNG metadata image, got: {image}"
        return True


NODE_CLASS_MAPPINGS = {
    "SterilizeWorkflowJsonFromFile": SterilizeWorkflowJsonFromFile,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SterilizeWorkflowJsonFromFile": "Benodes Workflow Sanitizer",
}
