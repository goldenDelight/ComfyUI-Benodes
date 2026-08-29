from __future__ import annotations

import base64
import io
import json
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
from comfy.utils import ProgressBar, common_upscale


def _image_tensor_to_pil(image: torch.Tensor) -> Image.Image:
    array = image.detach().cpu().clamp(0, 1).numpy()
    array = (array * 255.0).round().astype(np.uint8)
    return Image.fromarray(array, "RGB")


def _pil_to_data_url(image: Image.Image, max_dim: int = 768) -> str:
    image = image.convert("RGB")
    if max(image.size) > max_dim:
        image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", quality=82)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{payload}"


def _mask_to_data_url(mask: torch.Tensor) -> str:
    array = mask.detach().cpu().squeeze().clamp(0, 1).numpy()
    alpha = (array * 255.0).round().astype(np.uint8)
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[..., 0] = 40
    rgba[..., 1] = 220
    rgba[..., 2] = 120
    rgba[..., 3] = alpha
    image = Image.fromarray(rgba, "RGBA")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def _blank_masks(count: int, height: int, width: int) -> torch.Tensor:
    return torch.zeros((count, height, width), dtype=torch.float32)


def _combine_logits_to_mask(mask_logits: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if mask_logits is None:
        return torch.zeros((height, width), dtype=torch.float32)
    mask_logits = mask_logits.detach().cpu()
    if mask_logits.ndim == 4:
        masks = mask_logits[:, 0] > 0.0
    elif mask_logits.ndim == 3:
        masks = mask_logits > 0.0
    else:
        masks = mask_logits.squeeze() > 0.0
        if masks.ndim == 2:
            return masks.float()
    combined = torch.any(masks, dim=0).float()
    if combined.shape != (height, width):
        combined = torch.nn.functional.interpolate(
            combined[None, None],
            size=(height, width),
            mode="nearest",
        )[0, 0]
    return combined


class BenVideoKeyframeSAM2MaskEditor:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "sam2_model": ("SAM2MODEL",),
                "keyframe_interval": ("INT", {"default": 12, "min": 1, "max": 4096, "step": 1}),
                "include_last_frame": ("BOOLEAN", {"default": True}),
                "object_index": ("INT", {"default": 1, "min": 0, "max": 1024, "step": 1}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "mask_data": ("STRING", {"default": "{}", "multiline": True}),
            },
            "optional": {
                "sam2_image_model": ("SAM2MODEL",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("keyframes", "keyframe_masks", "full_mask", "keyframe_indexes")
    FUNCTION = "run"
    CATEGORY = "Benodes/video"
    OUTPUT_NODE = True

    def _keyframe_indexes(self, count: int, interval: int, include_last_frame: bool) -> list[int]:
        indexes = list(range(0, count, max(1, int(interval))))
        if include_last_frame and count > 0 and indexes[-1] != count - 1:
            indexes.append(count - 1)
        return indexes

    def _parse_prompts(self, mask_data: str, keyframe_count: int, height: int, width: int) -> dict[int, dict[str, Any]]:
        try:
            parsed: dict[str, Any] = json.loads(mask_data or "{}")
        except json.JSONDecodeError:
            parsed = {}
        raw_prompts = parsed.get("prompts", {}) if isinstance(parsed, dict) else {}
        if not isinstance(raw_prompts, dict):
            return {}

        prompts: dict[int, dict[str, Any]] = {}
        for raw_index, raw_prompt in raw_prompts.items():
            if not isinstance(raw_prompt, dict):
                continue
            try:
                keyframe_index = int(raw_index)
            except ValueError:
                continue
            if keyframe_index < 0 or keyframe_index >= keyframe_count:
                continue

            def points(name: str) -> list[tuple[float, float]]:
                out = []
                for point in raw_prompt.get(name, []) or []:
                    try:
                        out.append((float(point["x"]) * width, float(point["y"]) * height))
                    except (KeyError, TypeError, ValueError):
                        pass
                return out

            prompt: dict[str, Any] = {
                "positive": points("positive"),
                "negative": points("negative"),
            }
            box = raw_prompt.get("box")
            if isinstance(box, dict):
                try:
                    x1 = float(box["x1"]) * width
                    y1 = float(box["y1"]) * height
                    x2 = float(box["x2"]) * width
                    y2 = float(box["y2"]) * height
                    prompt["box"] = np.array([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], dtype=np.float32)
                except (KeyError, TypeError, ValueError):
                    pass
            if prompt["positive"] or prompt["negative"] or "box" in prompt:
                prompts[keyframe_index] = prompt
        return prompts

    def _segment_keyframe_prompts(
        self,
        keyframes: torch.Tensor,
        sam2_image_model: dict[str, Any] | None,
        prompts_by_keyframe: dict[int, dict[str, Any]],
        keep_model_loaded: bool,
    ) -> dict[int, torch.Tensor]:
        if sam2_image_model is None or not prompts_by_keyframe:
            return {}
        if sam2_image_model["segmentor"] != "single_image":
            raise ValueError("sam2_image_model must be a SAM2 model loaded with segmentor=single_image")

        model = sam2_image_model["model"]
        device = sam2_image_model["device"]
        dtype = sam2_image_model["dtype"]
        offload_device = mm.unet_offload_device()
        _, height, width, _ = keyframes.shape

        try:
            model.to(device)
        except Exception:
            model.model.to(device)

        masks_by_keyframe: dict[int, torch.Tensor] = {}
        autocast_condition = not mm.is_device_mps(device)
        with torch.autocast(mm.get_autocast_device(device), dtype=dtype) if autocast_condition else nullcontext():
            for keyframe_index, prompt in sorted(prompts_by_keyframe.items()):
                image_np = (keyframes[keyframe_index].contiguous().detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
                model.set_image(image_np)

                pos = prompt.get("positive", [])
                neg = prompt.get("negative", [])
                coords = np.array(pos + neg, dtype=np.float32) if pos or neg else None
                labels = np.array(([1] * len(pos)) + ([0] * len(neg)), dtype=np.int32) if pos or neg else None
                out_masks, scores, _logits = model.predict(
                    point_coords=coords,
                    point_labels=labels,
                    box=prompt.get("box"),
                    multimask_output=True,
                )

                if out_masks.ndim == 3:
                    sorted_ind = np.argsort(scores)[::-1]
                    mask = out_masks[sorted_ind][0]
                else:
                    mask = np.any(out_masks, axis=0)
                    mask = np.squeeze(mask)
                mask_tensor = torch.from_numpy(mask.astype(np.float32)).squeeze()
                if mask_tensor.shape != (height, width):
                    mask_tensor = torch.nn.functional.interpolate(
                        mask_tensor[None, None],
                        size=(height, width),
                        mode="nearest",
                    )[0, 0]
                masks_by_keyframe[keyframe_index] = mask_tensor.cpu()

        if not keep_model_loaded:
            try:
                model.to(offload_device)
            except Exception:
                model.model.to(offload_device)
            mm.soft_empty_cache()

        return masks_by_keyframe

    def _propagate_masks(
        self,
        images: torch.Tensor,
        sam2_model: dict[str, Any],
        indexes: list[int],
        prompts_by_keyframe: dict[int, dict[str, Any]],
        seed_masks_by_keyframe: dict[int, torch.Tensor],
        object_index: int,
        keep_model_loaded: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, height, width, _ = images.shape
        if not prompts_by_keyframe and not seed_masks_by_keyframe:
            return _blank_masks(batch, height, width), _blank_masks(len(indexes), height, width)

        model = sam2_model["model"]
        device = sam2_model["device"]
        dtype = sam2_model["dtype"]
        segmentor = sam2_model["segmentor"]
        offload_device = mm.unet_offload_device()

        if segmentor != "video":
            raise ValueError("Ben Video Keyframe SAM2 Mask Editor requires a SAM2 model loaded with segmentor=video")

        model_input_image_size = model.image_size
        model_images = common_upscale(
            images.movedim(-1, 1),
            model_input_image_size,
            model_input_image_size,
            "bilinear",
            "disabled",
        ).movedim(1, -1)

        model.to(device)
        autocast_condition = not mm.is_device_mps(device)
        with torch.autocast(mm.get_autocast_device(device), dtype=dtype) if autocast_condition else nullcontext():
            if hasattr(self, "inference_state"):
                try:
                    model.reset_state(self.inference_state)
                except Exception:
                    pass

            self.inference_state = model.init_state(
                model_images.permute(0, 3, 1, 2).contiguous(),
                height,
                width,
                device=device,
            )

            keyframe_direct_masks: dict[int, torch.Tensor] = dict(seed_masks_by_keyframe)
            for keyframe_index, prompt in sorted(prompts_by_keyframe.items()):
                if keyframe_index in seed_masks_by_keyframe:
                    continue
                frame_index = indexes[keyframe_index]
                pos = prompt.get("positive", [])
                neg = prompt.get("negative", [])
                coords = np.array(pos + neg, dtype=np.float32) if pos or neg else None
                labels = np.array(([1] * len(pos)) + ([0] * len(neg)), dtype=np.int32) if pos or neg else None
                _, _out_obj_ids, out_mask_logits = model.add_new_points_or_box(
                    inference_state=self.inference_state,
                    frame_idx=frame_index,
                    obj_id=object_index,
                    points=coords,
                    labels=labels,
                    clear_old_points=True,
                    box=prompt.get("box"),
                )
                keyframe_direct_masks[keyframe_index] = _combine_logits_to_mask(out_mask_logits, height, width)

            for keyframe_index, mask in sorted(seed_masks_by_keyframe.items()):
                frame_index = indexes[keyframe_index]
                model.add_new_mask(
                    inference_state=self.inference_state,
                    frame_idx=frame_index,
                    obj_id=object_index,
                    mask=mask.to(device),
                )

            pbar = ProgressBar(batch)
            video_segments: dict[int, np.ndarray] = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in model.propagate_in_video(self.inference_state):
                _, _, mask_h, mask_w = out_mask_logits.shape
                combined_mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
                for i, _out_obj_id in enumerate(out_obj_ids):
                    out_mask = (out_mask_logits[i] > 0.0).detach().cpu().numpy()
                    combined_mask = np.logical_or(combined_mask, out_mask)
                video_segments[out_frame_idx] = combined_mask
                pbar.update(1)

        if not keep_model_loaded:
            model.to(offload_device)
            try:
                model.reset_state(self.inference_state)
            except Exception:
                pass
            mm.soft_empty_cache()

        ordered_masks = []
        for frame_index in range(batch):
            mask = video_segments.get(frame_index)
            if mask is None:
                ordered_masks.append(torch.zeros((height, width), dtype=torch.float32))
            else:
                mask_tensor = torch.from_numpy(mask).float().squeeze()
                if mask_tensor.shape != (height, width):
                    mask_tensor = torch.nn.functional.interpolate(
                        mask_tensor[None, None],
                        size=(height, width),
                        mode="nearest",
                    )[0, 0]
                ordered_masks.append(mask_tensor.cpu())
        full_mask = torch.stack(ordered_masks, dim=0)
        for keyframe_index, mask in keyframe_direct_masks.items():
            full_mask[indexes[keyframe_index]] = mask

        keyframe_masks = _blank_masks(len(indexes), height, width)
        for keyframe_index, mask in keyframe_direct_masks.items():
            keyframe_masks[keyframe_index] = mask
        return full_mask, keyframe_masks

    def run(
        self,
        images: torch.Tensor,
        sam2_model: dict[str, Any],
        keyframe_interval: int,
        include_last_frame: bool,
        object_index: int,
        keep_model_loaded: bool,
        mask_data: str,
        sam2_image_model: dict[str, Any] | None = None,
    ):
        batch, height, width, _ = images.shape
        indexes = self._keyframe_indexes(batch, keyframe_interval, include_last_frame)
        keyframes = images[indexes].clone()
        prompts_by_keyframe = self._parse_prompts(mask_data, len(indexes), height, width)
        seed_masks_by_keyframe = self._segment_keyframe_prompts(
            keyframes,
            sam2_image_model,
            prompts_by_keyframe,
            keep_model_loaded,
        )
        full_mask, keyframe_masks = self._propagate_masks(
            images,
            sam2_model,
            indexes,
            prompts_by_keyframe,
            seed_masks_by_keyframe,
            object_index,
            keep_model_loaded,
        )

        previews = [_pil_to_data_url(_image_tensor_to_pil(image)) for image in keyframes]
        ui = {
            "keyframes": previews,
            "indexes": indexes,
            "width": [width],
            "height": [height],
            "keyframe_mask_previews": [_mask_to_data_url(mask) for mask in keyframe_masks],
            "prompted_keyframes": sorted(prompts_by_keyframe.keys()),
        }
        return {
            "ui": ui,
            "result": (keyframes, keyframe_masks, full_mask, ",".join(str(i) for i in indexes)),
        }


NODE_CLASS_MAPPINGS = {
    "BenVideoKeyframeSAM2MaskEditor": BenVideoKeyframeSAM2MaskEditor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BenVideoKeyframeSAM2MaskEditor": "Ben Video Keyframe SAM2 Mask Editor",
}
