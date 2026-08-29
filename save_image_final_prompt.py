from __future__ import annotations

from nodes import SaveImage

from .dynamic_workflow_metadata import patch_prompt_and_extra_pnginfo


class SaveImageWithResolvedPrompt(SaveImage):
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple[str, dict[str, object]]]]:
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "resolved_text": ("STRING", {"default": "", "multiline": True, "forceInput": True}),
            },
            "optional": {
                "prompt_role": (["positive", "negative"], {"default": "positive"}),
                "sampler_node_id": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "target_node_id": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "prompt_input_name": ("STRING", {"default": ""}),
                "workflow_widget_name": ("STRING", {"default": ""}),
                "workflow_widget_index": ("INT", {"default": -1, "min": -1, "max": 4096}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "benodes"
    SEARCH_ALIASES = ["save image prompt", "save image workflow", "resolved prompt saver"]

    def save_images(
        self,
        images,
        filename_prefix: str = "ComfyUI",
        resolved_text: str = "",
        prompt_role: str = "positive",
        sampler_node_id: int = -1,
        target_node_id: int = -1,
        prompt_input_name: str = "",
        workflow_widget_name: str = "",
        workflow_widget_index: int = -1,
        prompt=None,
        extra_pnginfo=None,
    ):
        patched_prompt, patched_extra_pnginfo = patch_prompt_and_extra_pnginfo(
            prompt,
            extra_pnginfo,
            target_node_id=target_node_id,
            resolved_text=resolved_text,
            prompt_input_name=prompt_input_name or "text",
            workflow_widget_name=workflow_widget_name or prompt_input_name or "text",
            workflow_widget_index=workflow_widget_index,
            prompt_role=prompt_role,
            sampler_node_id=sampler_node_id,
        )
        return super().save_images(
            images,
            filename_prefix=filename_prefix,
            prompt=patched_prompt,
            extra_pnginfo=patched_extra_pnginfo,
        )


NODE_CLASS_MAPPINGS = {
    "SaveImageWithResolvedPrompt": SaveImageWithResolvedPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveImageWithResolvedPrompt": "Benodes Save Image With Resolved Prompt",
}
