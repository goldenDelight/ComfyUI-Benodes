from __future__ import annotations

import base64
import io

import numpy as np
import requests
from PIL import Image


class BenOpenAIVision:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "user_prompt": (
                    "STRING",
                    {"multiline": True, "default": "Describe this image."},
                ),
                "system_prompt": (
                    "STRING",
                    {"multiline": True, "default": "You are a helpful vision assistant."},
                ),
                "base_url": (
                    "STRING",
                    {"default": "http://127.0.0.1:65267/v1"},
                ),
                "model": ("STRING", {"default": "Qwen-Image-Bench"}),
                "max_tokens": (
                    "INT",
                    {
                        "default": 512,
                        "min": 1,
                        "max": 16384,
                        "tooltip": (
                            "Response-token allowance when reasoning has a finite "
                            "limit; combined generation limit when reasoning is unlimited."
                        ),
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "top_p": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "timeout_seconds": (
                    "INT",
                    {"default": 900, "min": 10, "max": 7200, "step": 10},
                ),
                "enable_reasoning": ("BOOLEAN", {"default": True}),
                "reasoning_token_limit": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 16384,
                        "step": 1,
                        "tooltip": "Maximum reasoning tokens. 0 means unlimited.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("Response", "Reasoning")
    FUNCTION = "evaluate"
    CATEGORY = "ComfyExpo/LLM"

    @staticmethod
    def _image_data_url(image) -> str:
        array = image[0].detach().cpu().clamp(0, 1).numpy()
        rgb = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        pil_image = Image.fromarray(rgb).convert("RGB")
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=90)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    @staticmethod
    def _prompt_text(value) -> str:
        # Inspire Prompt Extractor returns (node_type, text) even though its
        # declared output type is STRING. Accept both that tuple and plain text.
        if isinstance(value, (tuple, list)):
            if len(value) >= 2 and isinstance(value[1], str):
                return value[1]
            return " ".join(str(item) for item in value)
        return str(value)

    def evaluate(
        self,
        image,
        user_prompt,
        system_prompt,
        base_url,
        model,
        max_tokens,
        temperature,
        top_p,
        seed,
        timeout_seconds,
        enable_reasoning,
        reasoning_token_limit,
    ):
        wire_reasoning_limit = (
            -1 if reasoning_token_limit == 0 else reasoning_token_limit
        )
        wire_max_tokens = max_tokens
        if enable_reasoning and reasoning_token_limit > 0:
            wire_max_tokens += reasoning_token_limit

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._prompt_text(user_prompt)},
                        {
                            "type": "image_url",
                            "image_url": {"url": self._image_data_url(image)},
                        },
                    ],
                },
            ],
            "max_tokens": wire_max_tokens,
            # llama.cpp uses -1 for unlimited and 0 to stop reasoning
            # immediately. Keep the node-facing convention friendlier: 0 means
            # unlimited, and translate it for every request.
            "thinking_budget_tokens": wire_reasoning_limit,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stream": False,
            "chat_template_kwargs": {
                "enable_thinking": enable_reasoning,
                "preserve_thinking": False,
            },
        }

        endpoint = f"{base_url.rstrip('/')}/chat/completions"
        response = requests.post(
            endpoint,
            json=payload,
            headers={"Authorization": "Bearer local", "Content-Type": "application/json"},
            timeout=timeout_seconds,
        )
        if not response.ok:
            raise RuntimeError(
                f"OpenAI-compatible server returned HTTP {response.status_code}: "
                f"{response.text}"
            )
        message = response.json()["choices"][0]["message"]
        return (
            str(message.get("content") or ""),
            str(message.get("reasoning_content") or ""),
        )


NODE_CLASS_MAPPINGS = {"BenOpenAIVision": BenOpenAIVision}
NODE_DISPLAY_NAME_MAPPINGS = {"BenOpenAIVision": "Benodes OpenAI Vision"}
