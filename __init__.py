"""
ComfySwarmModelPresets — ComfyUI custom nodes for preset-based model selection
backed by SwarmUI metadata.

Exposes:
  - PresetCheckpoint_<compat_class>  — checkpoint loaders pre-filtered by compat class
  - PresetLora_<compat_class>        — LoRA loaders pre-filtered by compat class, chainable
  - PromptCompiler                   — concatenates trigger phrases into a base prompt

Classes are generated dynamically from presets.json at import time.
"""

from .nodes import build_node_classes
from .iso_nodes import build_iso_node_classes

NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = build_node_classes()

# Merge isometric utility nodes
_iso_classes, _iso_display = build_iso_node_classes()
NODE_CLASS_MAPPINGS.update(_iso_classes)
NODE_DISPLAY_NAME_MAPPINGS.update(_iso_display)

WEB_DIRECTORY = None

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
