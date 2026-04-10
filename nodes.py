"""
Node definitions for ComfySwarmModelPresets.

Classes are generated per compat_class from presets.json, so that dropdowns
are structurally filtered (you cannot pick an SDXL LoRA from a Flux checkpoint's
LoRA dropdown). A single PromptCompiler node is registered statically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# ComfyUI runtime imports — available when this file is loaded inside ComfyUI.
import comfy.sd
import comfy.utils
import folder_paths


PRESETS_PATH = Path(__file__).parent / "presets.json"
CATEGORY_ROOT = "ComfySwarmModelPresets"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sanitize(compat_class: str) -> str:
    """Turn 'stable-diffusion-xl-v1' into 'stable_diffusion_xl_v1' for class names."""
    return compat_class.replace("-", "_").replace(".", "_")


def _load_presets() -> dict[str, Any]:
    if not PRESETS_PATH.exists():
        print(f"[ComfySwarmModelPresets] WARNING: {PRESETS_PATH} not found. "
              f"Only PromptCompiler will be registered.")
        return {}
    try:
        with open(PRESETS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"[ComfySwarmModelPresets] ERROR: presets.json is invalid JSON: {e}")
        return {}


# ---------------------------------------------------------------------------
# dynamic class factories
# ---------------------------------------------------------------------------

def _make_checkpoint_class(compat_class: str, checkpoints: list[dict]):
    """Build a PresetCheckpoint_<compat_class> node class for the given entries."""
    name_to_filename = {c["name"]: c["filename"] for c in checkpoints}
    name_to_resolution = {
        c["name"]: c.get("resolution", [1024, 1024]) for c in checkpoints
    }
    display_names = list(name_to_filename.keys())
    category = f"{CATEGORY_ROOT}/{compat_class}"

    class PresetCheckpointNode:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"preset": (display_names,)}}

        RETURN_TYPES = ("MODEL", "CLIP", "VAE", "INT", "INT")
        RETURN_NAMES = ("MODEL", "CLIP", "VAE", "width", "height")
        FUNCTION = "load"
        CATEGORY = category

        def load(self, preset):
            ckpt_name = name_to_filename[preset]
            ckpt_path = folder_paths.get_full_path("checkpoints", ckpt_name)
            if ckpt_path is None:
                raise FileNotFoundError(
                    f"[ComfySwarmModelPresets] checkpoint not found on disk: {ckpt_name}"
                )
            out = comfy.sd.load_checkpoint_guess_config(
                ckpt_path,
                output_vae=True,
                output_clip=True,
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
            )
            width, height = name_to_resolution[preset]
            return (out[0], out[1], out[2], int(width), int(height))

    PresetCheckpointNode.__name__ = f"PresetCheckpoint_{_sanitize(compat_class)}"
    return PresetCheckpointNode


def _make_lora_class(compat_class: str, loras: list[dict]):
    """Build a PresetLora_<compat_class> node class for the given entries."""
    name_to_filename = {l["name"]: l["filename"] for l in loras}
    name_to_triggers = {l["name"]: l.get("triggers", []) for l in loras}
    name_to_default_strength = {
        l["name"]: float(l.get("default_strength", 1.0)) for l in loras
    }
    display_names = list(name_to_filename.keys())
    category = f"{CATEGORY_ROOT}/{compat_class}"

    # Pick a reasonable default strength for the widget from the first entry;
    # ComfyUI only supports one default per widget, not per-dropdown-value.
    widget_default_strength = (
        name_to_default_strength[display_names[0]] if display_names else 1.0
    )

    class PresetLoraNode:
        @classmethod
        def INPUT_TYPES(cls):
            return {
                "required": {
                    "model": ("MODEL",),
                    "clip": ("CLIP",),
                    "preset": (display_names,),
                    "strength_model": (
                        "FLOAT",
                        {"default": widget_default_strength, "min": -20.0, "max": 20.0, "step": 0.05},
                    ),
                    "strength_clip": (
                        "FLOAT",
                        {"default": widget_default_strength, "min": -20.0, "max": 20.0, "step": 0.05},
                    ),
                },
                "optional": {
                    "previous_triggers": ("STRING", {"forceInput": True}),
                },
            }

        RETURN_TYPES = ("MODEL", "CLIP", "STRING")
        RETURN_NAMES = ("MODEL", "CLIP", "triggers")
        FUNCTION = "load"
        CATEGORY = category

        def load(
            self,
            model,
            clip,
            preset,
            strength_model,
            strength_clip,
            previous_triggers: str = "",
        ):
            lora_name = name_to_filename[preset]

            if strength_model == 0 and strength_clip == 0:
                model_out, clip_out = model, clip
            else:
                lora_path = folder_paths.get_full_path("loras", lora_name)
                if lora_path is None:
                    raise FileNotFoundError(
                        f"[ComfySwarmModelPresets] LoRA not found on disk: {lora_name}"
                    )
                lora_data = comfy.utils.load_torch_file(lora_path, safe_load=True)
                model_out, clip_out = comfy.sd.load_lora_for_models(
                    model, clip, lora_data, strength_model, strength_clip
                )

            # Compose cumulative triggers: previous (if any) + this preset's triggers.
            parts: list[str] = []
            if previous_triggers and previous_triggers.strip():
                parts.append(previous_triggers.strip())
            for t in name_to_triggers[preset]:
                if t and t.strip():
                    parts.append(t.strip())
            combined = ", ".join(parts)

            return (model_out, clip_out, combined)

    PresetLoraNode.__name__ = f"PresetLora_{_sanitize(compat_class)}"
    return PresetLoraNode


# ---------------------------------------------------------------------------
# static nodes
# ---------------------------------------------------------------------------

class PromptCompiler:
    """Concatenate trigger phrases into a base prompt."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "triggers": ("STRING", {"forceInput": True}),
                "mode": (["prepend", "append", "replace"], {"default": "prepend"}),
                "separator": ("STRING", {"default": ", "}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "compile"
    CATEGORY = CATEGORY_ROOT

    def compile(self, prompt, triggers, mode, separator):
        prompt = (prompt or "").strip()
        triggers = (triggers or "").strip()

        if not triggers:
            return (prompt,)
        if mode == "replace" or not prompt:
            return (triggers,)
        if mode == "prepend":
            return (f"{triggers}{separator}{prompt}",)
        if mode == "append":
            return (f"{prompt}{separator}{triggers}",)
        return (prompt,)


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def build_node_classes() -> tuple[dict, dict]:
    """Read presets.json and return (NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)."""
    presets = _load_presets()
    class_mappings: dict = {}
    display_name_mappings: dict = {}

    for compat_class, data in presets.items():
        if not isinstance(data, dict):
            continue

        checkpoints = data.get("checkpoints") or []
        loras = data.get("loras") or []
        safe = _sanitize(compat_class)

        if checkpoints:
            cls = _make_checkpoint_class(compat_class, checkpoints)
            key = f"PresetCheckpoint_{safe}"
            class_mappings[key] = cls
            display_name_mappings[key] = f"Preset Checkpoint [{compat_class}]"

        if loras:
            cls = _make_lora_class(compat_class, loras)
            key = f"PresetLora_{safe}"
            class_mappings[key] = cls
            display_name_mappings[key] = f"Preset LoRA [{compat_class}]"

    # Static nodes
    class_mappings["PromptCompiler"] = PromptCompiler
    display_name_mappings["PromptCompiler"] = "Prompt Compiler"

    print(
        f"[ComfySwarmModelPresets] registered {len(class_mappings)} node(s) "
        f"across {len(presets)} compat class(es)"
    )
    return class_mappings, display_name_mappings
