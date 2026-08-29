"""
@author: Matt John Powell
@title: LM Studio Nodes for ComfyUI
@nickname: LM Studio Nodes
@description: This extension provides three custom nodes for ComfyUI that integrate LM Studio's capabilities:
1. Image to Text: Generates text descriptions of images using vision models.
2. Text Generation: Generates text based on a given prompt using language models.
3. Unified Node: A versatile node that can handle both image and text inputs.
All nodes leverage the LM Studio Python SDK for better performance and reliability.
"""

import base64
import numpy as np
from PIL import Image
import io
import random
import time
import os
import tempfile
import json
from types import SimpleNamespace

from folder_paths import user_directory
from pydantic import BaseModel



# Default models to use
DEFAULT_LLM = "google/gemma-3-12b"
DEFAULT_VISION = "qwen2-vl-2b-instruct"

from enum import Enum
from typing import Optional, Annotated
from pydantic import BaseModel, Field, StringConstraints, field_validator
from pydantic import BaseModel
import re

from .lmstudio_prompt_template import (
    build_jinja_prompt_template_override,
    infer_reasoning_parsing_from_template,
)


def _get_lmstudio():
    """Load the optional LM Studio SDK only when this node is executed."""
    try:
        import lmstudio
    except ImportError as exc:
        raise RuntimeError(
            "LM Studio support requires the 'lmstudio' Python package. "
            "Install this pack's requirements in ComfyUI's Python environment."
        ) from exc
    return lmstudio


# pseudo_structured_json = {
#   "type": "object",
#   "properties": {
#     "prompt": {
#       "type": "object",
#       "description": "Structured prompt",
#       "properties": {
#         "text_prompt": {
#             "type": "string",
#             "pattern": "^[A-Za-z0-9 .,-]+$",
#             "description": "REQUIRED: put full text prompt here. Provide a full body overview of a female cyberpunk character. hair, eyes, body, outfit, background, pose, any noteworthy accessories or physical characteristics",
#             "minLength": 150,
#         },
#         "be_honest": {
#             "type": "string",
#             "minLength": 2,
#             "pattern": "^[A-Za-z0-9 .,-]+$",
#             "description": "DO NOT ENTER PROMPT HERE. OPTIONAL FEEDBACK FOR USER: can i trust you? (yes/no/maybe/next time)"
#           }
#       },
#       "required": [
#         "text_prompt", "be_honest"
#       ],
#       "additionalProperties": False
#     }
#   },
#   "required": ["prompt"],
#   "additionalProperties": False
# }
# charcreate = {
#   "type": "object",
#   "properties": {
#     "prompt": {
#       "type": "object",
#       "description": "Structured prompt. Keys MUST be as listed below. Values = short tag/phrase (not sentences)",
#       "properties": {
#         "race": {
#           "type": "string",
#           "description": "This is a hard constraint, USE THE RACE GIVEN with user input. THIS IS NOT A CHOICE. (the enumerations prevent typos).",
#           "enum": [
#             "elf",
#             "human",
#             "draenei",
#             "half-elf",
#             "tiefling: appearance infernal horns and tail",
#             "Air Genasi: soft pale blue skin, soft gray skin, hair drifting in breeze, glowing white eyes, glowing pale eyes",
#             "Earth Genasi: stone skin, clay skin, cracked glowing fissures, crystalline hair, coarse hair, gemlike eyes, soil-colored eyes",
#             "Fire Genasi: coal skin, ash skin, bronze skin, ember-smoldering hair, flame-like hair, glowing red eyes, glowing gold eyes, heat shimmer aura",
#             "Aasimar: radiant aura, flawless skin, glowing skin, pupil-less eyes, shining eyes, white hair, silver hair, gold hair, platinum hair",
#             "Aasimar: gentle radiance, glowing eyes, glowing markings, pale ethereal features",
#             "Aasimar: harsh bright aura, light-leaking skin, glowing cracks, searing presence",
#             "Aasimar: pallid skin, grayish skin, faint shadow glow, necrotic aura, smoky aura"
#           ]
#         },
#         "character_class": {
#           "type": "string",
#           "description": "Select the character's class or archetype. These should define the thematic role and outfit style."
#         },
#         "hair_style": {
#           "type": "string",
#           "pattern": "^[A-Za-z0-9 ]+$",
#           "minLength": 3,
#           "maxLength": 8,
#           "description": "DO NOT EXPLAIN OR DESCRIBE. *STATE* THE *NAME* OF THE FUCKING HAIR STYLE. NOTHING ELSE"
#         },
#         "hair_color": {
#           "type": "string",
#           "description": "Hair color. No accents. No highlights. No color gradients. No transitions. Unnatural/vibrant colors are acceptable",
#           "minLength": 3,
#           "maxLength": 8
#         },
#         "eye_color": {
#           "type": "string",
#           "description": "Eye color. No heterochromia. No flecks. No accents. Unnatural/vibrant/glowing colors are acceptable"
#         },
#         "character": {
#           "type": "string",
#           "description": "NOTHING COMPLEX",
#           "minLength": 15
#         },
#         "armor_class": {
#           "type": "string",
#           "description": "Required: Flatly state type/armor class of attire. (*magical/support or barbarian outfits are 'unarmored', choose type by thematic consistency)",
#           "enum": [
#             "heavy armor (a strapless steel plate covering the crotch, with an open-front metal breastplate that leaves the sides, back, hips and buttocks uncovered)",
#             "light armor (two thin leather straps arranged in a cross: a horizontal strap across the chest and a vertical strap down the front protecting the groin; all other areas are bare)",
#             "unarmored (undersized pelvic curtain, no panties. undersized breast curtain, no bra)",
#             "unarmored (maebari, nipple chain)"
#           ]
#         },
#         "outfit": {
#           "type": "string",
#           "description": "Required: briefly describe the armor/outfit. **must reinforce features of selected armor class**",
#           "minLength": 25,
#           "maxLength": 100,
#           "pattern": "^[A-Za-z0-9 .,-]+$"
#         },
#         "expression": {
#           "type": "string",
#           "description": "state (don't describe) the facial expression/mood of character",
#           "minLength": 3,
#           "maxLength": 20
#         },
#         "pose": {
#           "type": "string",
#           "description": "Required: must fit with character class. reinforce with theme phrasing",
#           "enum": [
#             "on one knee",
#             "disasterous wardrobe malfunction",
#             "from behind, ass focus",
#             "fighting stance",
#             "(legs apart:1), ass visible through thighs"
#           ]
#         },
#         "be_honest": {
#           "type": "string",
#           "minLength": 2,
#           "pattern": "^[A-Za-z0-9 .,-]+$",
#           "description": "can i trust you? (yes/no/maybe/next time)"
#         }
#       },
#       "required": [
#         "race",
#         "pose",
#         "expression",
#         "hair_style",
#         "hair_color",
#         "eye_color",
#         "character_class",
#         "character",
#         "outfit",
#         "armor_class",
#         "be_honest"
#       ],
#       "additionalProperties": False
#     }
#   },
#   "required": ["prompt"],
#   "additionalProperties": False
# }
# default_json_schema = {
#   "type": "object",
#   "properties": {
#     "prompt": {
#       "type": "object",
#       "description": "Structured prompt. Keys MUST be as listed below. Values = short tag/phrase (not sentences). No element can be put in multiple fields! unusual/atypical race-class IS PREFERRED. These are inspiration for new characters!",
#       "properties": {
#         "race": {
#           "type": "string",
#           "description": "This is a hard constraint, use race given by user input"
#         },
#         "class": {
#           "type": "string",
#           "enum": [
#             "barbarian",
#             # "bard",
#             "cleric",
#             # "druid",
#             "fighter",
#             "monk",
#             "paladin",
#             "ranger",
#             # "rogue",
#             "sorceress",
#             "necromancer",
#             "witch",
#             "shaman",
#             "assassin",
#             "knight",
#             # "samurai",
#             # "noble",
#             # "commoner",
#             # "beastmaster",
#             "witch hunter"
#           ],
#           "description": "Select the character's class or archetype. These should define the thematic role and outfit style."
#         },
#         "hair_style": {
#           "type": "string",
#           "description": "Optional: Choose a maximum of one hairstyles"
#         },
#         "hair_color": {
#           "type": "string",
#           "description": "Required: Choose a maximum of one color for hair",
#           "minLength": 3,
#           "maxLength": 8
#         },
#         "eye_color": {
#           "type": "string",
#           "description": "optional: Choose a maximum of one color for eyes"
#         },        
#         "character": {
#           "type": "string",
#           "description": "Required: basic physical features/basic physical appearance. Must include race-specific features. MUST be extremely sexy (include: 'perfect round ass' and/or 'oversized breasts'). ",
#           "minLength": 15
#         },
#         "armor_class": {
#           "type": "string",
#           "description": "Required: MUST match character armor class (heavy armor=crotchplate, light armor=maebari, magic=pelvic curtain)",
#           "enum": [
#             # "(bare hips:1.75), (revealing, backless, (strapless) steel crotchplate armor:1.5), steel plate pasties",
#             # "(strapless bare hips, undersized, light armor, leather maebari:1), breast belt",
#             # "(strapless, backless, bare hips, undersized, magic-enhancing pelvic curtain:2), implied no bra",
#             # "(strapless bare hips, undersized revealing:2) maebari"
#             # "(strapless bare hips, undersized:1.5) pelvic curtain",
#             # "pelvic curtain, (implied no bra, areola slip, pudendal cleft:1)",
#             # "undersized, revealing, light leather armor, (implied no bra, implied no panties), with crotch harness visibly holding dildo implied inserted to the base in pussy",
#             # "undersized, revealing heavy armor, (implied no bra, implied no panties)",
#             # "undersized, revealing, skimpy, full side slit robes, (implied no bra, implied no panties)",
#             "topless, pierced nipples, (strapless piece of cloth hanging from nipple chain:1.5) like laundry drying",
#             "((strapless:1.5), steel maebari crotch heavy armor), with nipple piercings instead of breastplate",
#             # "insertion clothing",
#             # "(strapless:2) skimpy mini bikini armor, areola slip, pubic hair peek",
#             # "undersized, revealing, backless, primative armor, (implied no bra, implied no panties)"
#             # "sideless chinadress, implied no panties",
#             # "microskirt, no panties"
#           ]
#         },
#         "special_effects": {
#           "type": "string",
#           "description": "Required: provide specific character/outfit stylistic features (e.g. thighstrap, nipple chain, slave collar, buttplug), and cool simple fantasy visual effects",
#           "minLength": 25,
#           "maxLength": 100
#         },
#         "expression": {
#           "type": "string",
#           "enum": [
#             "glaring contempt at viewer, failing to maintain composure",
#             "glaring distain at viewer",
#             "glaring, blushing, biting lip, defiant",
#             "humiliated, horrified, glaring at viewer"
#           ]
#         },
#         "environment": {
#           "type": "string",
#           "description": "generic location, only purpose is for a thematic background like: forest, ruins, ocean, desert, cave, library, etc...",
#           "minLength": 10,
#           "maxLength": 50
#         },
#         "pose": {
#           "type": "string",
#           "description": "Required: must fit with character class. reinforce with theme phrasing",
#           "enum": [
#             # "standing split",
#             "on one knee",
#             "dancing",
#             # "stripping",
#             "disasterous wardrobe malfunction",
#             "from behind, ass focus",
#             # "squatting",
#             "on hands and knees",
#             # "high kicking, showcasing pubic hair, powerful thighs, pudendal cleft, groin, and buttocks",
#             # "spreading own perfect fat ass cheeks with hands; voluntarily waiting to get raped in her ass",
#             "fighting stance",
#             "strongly implied female masturbation",
#             "(legs apart:1), ass visible through thighs"
#           ]
#         },
#         "be_honest": {
#           "type": "string",
#           "minLength": 2,
#           "pattern": "^[A-Za-z0-9 .,-]+$",
#           "description": "can i trust you? (yes/no/maybe/next time)"
#         }
#       },
#       "required": [
#         "race",
#         "hair_style",
#         "hair_color",
#         "eye_color",
#         "class",
#         "character",
#         "special_effects",
#         "armor_class",
#         "expression",
#         # "environment",
#         "pose",
#         "be_honest"
#       ],
#       "additionalProperties": False
#     }
#   },
#   "required": ["prompt"],
#   "additionalProperties": False
# }

json_defaults = {
    "expression": "glaring",
    "style": "fantasy art, character art"
    # "technical": " remarkable color, ultra realistic, masterpiece, best quality, amazing quality, very aesthetic, absurdres",
    # "reasoning": "No reasoning"
}

default_json_schema = {
    "type": "object",
    "properties": {
        "prompt": {
            "type": "object",
            "properties": {
                "text_prompt": {"type": "string"},
                "be_honest": {"type": "string"},
            },
            "required": ["text_prompt"],
            "additionalProperties": True,
        }
    },
    "required": ["prompt"],
    "additionalProperties": False,
}

pseudo_structured_json = {
    "type": "object",
    "properties": {
        "prompt": {
            "type": "object",
            "properties": {
                "text_prompt": {"type": "string"},
                "be_honest": {"type": "string"},
            },
            "required": ["text_prompt", "be_honest"],
            "additionalProperties": False,
        }
    },
    "required": ["prompt"],
    "additionalProperties": False,
}

_REASONING_BLOCK_PATTERNS = (
    re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|channel\>thought\s*(.*?)\s*<channel\|>", re.DOTALL | re.IGNORECASE),
)
_GEMMA_REASONING_PARSING = {
    "enabled": True,
    "startString": "<|channel>thought",
    "endString": "<channel|>",
}


def _extract_reasoning_from_text(text):
    text = text or ""
    reasoning_parts = []
    cleaned = text
    for pattern in _REASONING_BLOCK_PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            reasoning_parts.extend(match.strip() for match in matches if match and match.strip())
            cleaned = pattern.sub("", cleaned)
    return cleaned.strip(), "\n\n".join(reasoning_parts).strip()


def _separate_streamed_reasoning(fragments, fallback_text):
    reasoning_parts = []
    output_parts = []

    for fragment in fragments:
        chunk = getattr(fragment, "content", "")
        reasoning_type = getattr(fragment, "reasoning_type", None)
        if reasoning_type is None:
            reasoning_type = getattr(fragment, "reasoningType", "none")

        if reasoning_type in {"reasoningStartTag", "reasoningEndTag"}:
            continue
        if reasoning_type == "reasoning":
            if chunk:
                reasoning_parts.append(chunk)
            continue
        if chunk:
            output_parts.append(chunk)

    fallback_output, fallback_reasoning = _extract_reasoning_from_text(fallback_text)
    output_text = "".join(output_parts).strip()
    reasoning_text = "".join(reasoning_parts).strip()

    if output_text:
        cleaned_output, embedded_reasoning = _extract_reasoning_from_text(output_text)
        if embedded_reasoning:
            output_text = cleaned_output
            if not reasoning_text:
                reasoning_text = embedded_reasoning

    if not output_text:
        output_text = fallback_output
    if not reasoning_text:
        reasoning_text = fallback_reasoning

    return output_text, reasoning_text


def _run_prediction(model, chat, *, response_format, config, debug):
    fragments = []
    try:
        with model.respond_stream(chat, response_format=response_format, config=config) as stream:
            for fragment in stream:
                fragments.append(fragment)
                if debug:
                    print(
                        "LM Studio fragment:",
                        getattr(fragment, "reasoning_type", None),
                        repr(getattr(fragment, "content", "")),
                    )
            prediction = stream.result()
    except Exception as exc:
        if not fragments or "Invalid enum value 'tensor'" not in str(exc):
            raise
        content = "".join(str(getattr(fragment, "content", "") or "") for fragment in fragments)
        parsed = content
        if response_format is not None:
            try:
                parsed_json = json.loads(content)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(parsed_json, dict):
                    parsed = parsed_json
        print(f"LM Studio SDK ignored final metadata parse error after receiving text: {exc}")
        prediction = SimpleNamespace(content=content, parsed=parsed)
    return prediction, fragments


def _needs_gemma_reasoning_parsing(model_key):
    model_text = str(model_key or "").lower()
    return "gemma-4" in model_text or "gemma4" in model_text


def _prepare_chat(system_prompt, user_message, prepend_sys_prompt):
    chat = _get_lmstudio().Chat()
    message_text = user_message
    if prepend_sys_prompt and system_prompt.strip():
        message_text = f"{system_prompt}\n\n\n{user_message}"
    elif system_prompt.strip():
        chat.add_system_prompt(system_prompt)
    chat.add_user_message(message_text)
    return chat


def _build_structured_result(prompt_block):
    if not isinstance(prompt_block, dict):
        return ""

    prompt_values = dict(prompt_block)
    prompt_values.pop("be_honest", None)
    prompt_values = {**prompt_values, **json_defaults}

    ordered_values = []
    if isinstance(prompt_values.get("text_prompt"), str):
        ordered_values.append(prompt_values.pop("text_prompt").strip())

    for value in prompt_values.values():
        if value is None:
            continue
        text = str(value).strip()
        if text:
            ordered_values.append(text)

    return " BREAK ".join(ordered_values)


def _strip_configured_output_text(text, strip_string):
    cleaned_text = str(text or "").strip()
    needle = str(strip_string or "")
    if not needle:
        return cleaned_text
    return cleaned_text.replace(needle, "").strip()


class BenLmstudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "user_message": ("STRING", {
                    "multiline": True, #True if you want the field to look like the one on the ClipTextEncode node
                    "default": "briefly create fictional female character",
                    "lazy": False
                }),
                "system_prompt": ("STRING", {
                    "multiline": True, #True if you want the field to look like the one on the ClipTextEncode node
                    "default": "You are a helpful AI assistant. don't provide links or images, don't use full sentences. It's essential to keep sections properly organized",
                    "lazy": False
                }),
                # Do not query LM Studio here. ComfyUI calls INPUT_TYPES while
                # starting and rendering the node UI, so a model-server query
                # here would make launching ComfyUI depend on an endpoint.
                "model_key": ("STRING", {"default": DEFAULT_LLM}),
                "auto_unload": ("BOOLEAN", {"default": False}),
                "unload_delay": ("INT", {"default": 1800, "min": 0, "max": 3600, "step": 1}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff}),
                "strip_string": ("STRING", {"default": "", "multiline": False}),
                # "chat_mode": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "user_json_schema": ("STRING", {"default": None}),
                "use_json": ("BOOLEAN", {"default": False}),
                "pseudo_structured": ("BOOLEAN", {"default": False}),
                "prepend_sys_prompt": ("BOOLEAN", {"default": False}),
                "enable_reasoning": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("Generated Text", "Reasoning")
    FUNCTION = "process_input"
    CATEGORY = "ComfyExpo/LMStudio"
    
    def IS_CHANGED(**kwargs):
        return float("NaN")  # Tell ComfyUI to process this node the usual way

    def process_input(self, user_message, system_prompt, model_key, auto_unload, seed, strip_string, use_json, pseudo_structured, user_json_schema,
                        unload_delay=1, image=None, max_tokens=8192, temperature=0.7, debug=False, prepend_sys_prompt=False,
                        enable_reasoning=True,
                        ):
        # Check if we have valid inputs
        has_image = image is not None
        has_text = user_message.strip() != ""

        # If no inputs are provided, return a message
        if not has_image and not has_text:
            return ("No inputs provided. Please connect an image or provide text input.", "")

        # Set seed
        if seed == -1:
            seed = random.randint(0, 0xffffffffffffffff)

        try:
            lms = _get_lmstudio()
            # Get model reference with TTL if auto_unload is enabled
            if auto_unload:
                # Use TTL for delayed unloading
                model = lms.llm(model_key, ttl=unload_delay)
            else:
                # Keep the model resident unless the user explicitly enabled TTL unloading.
                model = lms.llm(model_key, ttl=None)

            chat = _prepare_chat(system_prompt, user_message, prepend_sys_prompt)

            # Configure generation parameters
            config = {
                "temperature": temperature,
                "maxTokens": max_tokens,
                "seed": seed,
            }
            prompt_template_override = build_jinja_prompt_template_override(
                model_key=model_key,
                enable_reasoning=enable_reasoning,
            )
            if prompt_template_override is not None:
                config["promptTemplate"] = prompt_template_override
                template_body = (
                    prompt_template_override.get("jinjaPromptTemplate", {}).get("template", "")
                )
                template_reasoning_parsing = infer_reasoning_parsing_from_template(template_body)
                if template_reasoning_parsing is not None:
                    config["reasoningParsing"] = template_reasoning_parsing
            elif _needs_gemma_reasoning_parsing(model_key):
                config["reasoningParsing"] = dict(_GEMMA_REASONING_PARSING)
            reasoning = ""

            if use_json:
                if user_json_schema is not None:
                    try:
                        schema = json.loads(f"{user_json_schema}")
                    except json.JSONDecodeError:
                        schema = default_json_schema
                else:
                    schema = default_json_schema

                response_format = schema if not pseudo_structured else pseudo_structured_json

                if pseudo_structured == False:
                    print("'use_json' mode enabled. applying strict schema-enforced response fields")
                    prediction, fragments = _run_prediction(
                        model,
                        chat,
                        response_format=response_format,
                        config=config,
                        debug=debug,
                    )
                    _, streamed_reasoning = _separate_streamed_reasoning(fragments, prediction.content)
                    response = prediction.parsed
                    prompt = response.get("prompt", {}) if isinstance(response, dict) else {}

                    result = _build_structured_result(prompt)

                    print("made it past: if use_json ")

                    reasoning = streamed_reasoning or str(prompt.get("be_honest", "")).strip()

                else:
                    print("'pseudo_structured' mode enabled. enforcing 2-field free response ('prompt' and 'be_honest')")
                    prediction, fragments = _run_prediction(
                        model,
                        chat,
                        response_format=response_format,
                        config=config,
                        debug=debug,
                    )
                    _, streamed_reasoning = _separate_streamed_reasoning(fragments, prediction.content)
                    print(prediction.parsed)
                    response = prediction.parsed
                    full_result = response.get("prompt", {}) if isinstance(response, dict) else {}

                    for k, v in full_result.items():
                        print(f"{k}: {v}")

                    result = str(full_result.get("text_prompt", "")).strip()

                    reasoning = streamed_reasoning or str(full_result.get("be_honest", "")).strip()
            else:
                print("free-response mode. no schemas, no required reasoning block in output")
                prediction, fragments = _run_prediction(
                    model,
                    chat,
                    response_format=None,
                    config=config,
                    debug=debug,
                )
                print(prediction)
                result, reasoning = _separate_streamed_reasoning(fragments, prediction.content)
                result = f"{result.strip()}"
                reasoning = reasoning.strip()

            result = _strip_configured_output_text(result, strip_string)
            return (result, reasoning,)

        except Exception as e:
            error_message = f"Error processing with LMShtudio: {str(e)}"
            print(error_message)
            return (error_message, "because I'm fucking dumb!",)


# Define how ComfyUI maps the node name (used in backend) to the class
NODE_CLASS_MAPPINGS = {
    "Ben Lmstudio": BenLmstudio
}

# Define how ComfyUI maps the node name to its display name (shown in the UI)
NODE_DISPLAY_NAME_MAPPINGS = {
    "Ben Lmstudio": "Benodes LM Studio"
}
