from __future__ import annotations

from . import ben_expo_lmstudio
from . import clip_prompt_element_scores
from . import openai_vision
from . import openai_responses
from . import save_image_final_prompt
from . import sanitizer_node
from . import video_keyframe_sam2

# This node extends ComfyUI-smZNodes.  Keep the rest of the pack available
# when that optional custom-node dependency has not been installed.
try:
    from . import clip_text_encode_with_prompt
except ModuleNotFoundError as exc:
    if exc.name != "custom_nodes.ComfyUI_smZNodes":
        raise
    clip_text_encode_with_prompt = None
    print("[Benodes] Skipping Benodes CLIP Text Encode: install ComfyUI-smZNodes to enable it.")


def _merge_dicts(*sources: dict[str, object]) -> dict[str, object]:
    merged: dict[str, object] = {}
    for source in sources:
        merged.update(source)
    return merged


NODE_CLASS_MAPPINGS = _merge_dicts(
    getattr(ben_expo_lmstudio, "NODE_CLASS_MAPPINGS", {}),
    getattr(clip_prompt_element_scores, "NODE_CLASS_MAPPINGS", {}),
    getattr(clip_text_encode_with_prompt, "NODE_CLASS_MAPPINGS", {}),
    getattr(openai_vision, "NODE_CLASS_MAPPINGS", {}),
    getattr(openai_responses, "NODE_CLASS_MAPPINGS", {}),
    getattr(save_image_final_prompt, "NODE_CLASS_MAPPINGS", {}),
    getattr(sanitizer_node, "NODE_CLASS_MAPPINGS", {}),
    getattr(video_keyframe_sam2, "NODE_CLASS_MAPPINGS", {}),
)

NODE_DISPLAY_NAME_MAPPINGS = _merge_dicts(
    getattr(ben_expo_lmstudio, "NODE_DISPLAY_NAME_MAPPINGS", {}),
    getattr(clip_prompt_element_scores, "NODE_DISPLAY_NAME_MAPPINGS", {}),
    getattr(clip_text_encode_with_prompt, "NODE_DISPLAY_NAME_MAPPINGS", {}),
    getattr(openai_vision, "NODE_DISPLAY_NAME_MAPPINGS", {}),
    getattr(openai_responses, "NODE_DISPLAY_NAME_MAPPINGS", {}),
    getattr(save_image_final_prompt, "NODE_DISPLAY_NAME_MAPPINGS", {}),
    getattr(sanitizer_node, "NODE_DISPLAY_NAME_MAPPINGS", {}),
    getattr(video_keyframe_sam2, "NODE_DISPLAY_NAME_MAPPINGS", {}),
)

WEB_DIRECTORY = "./web"

