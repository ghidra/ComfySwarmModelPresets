"""
Isometric projection utility nodes for ComfyUI.

Computes normal maps and position maps from depth maps using
isometric projection math. Designed for the "ice" game engine's
coordinate conventions:
  X+ = bottom-right, Y+ = bottom-left, Z+ = up

Camera-to-world rotation matrix for standard isometric view:
  right  = ( 1/√2, -1/√2,  0   )
  up     = (-1/√6, -1/√6,  2/√6)
  -fwd   = ( 1/√3,  1/√3,  1/√3)
"""

from __future__ import annotations

import math
import torch
import numpy as np

CATEGORY = "ComfySwarmModelPresets/Isometric"

# Isometric camera-to-world rotation matrix columns:
#   col 0 = camera right  in world
#   col 1 = camera up     in world
#   col 2 = camera -forward (into scene) in world
_R_CW = np.array([
    [ 1/math.sqrt(2), -1/math.sqrt(6), 1/math.sqrt(3)],
    [-1/math.sqrt(2), -1/math.sqrt(6), 1/math.sqrt(3)],
    [ 0,               2/math.sqrt(6), 1/math.sqrt(3)],
], dtype=np.float32)


class IsoNormalFromDepth:
    """
    Compute a world-space normal map from a depth map using isometric projection.

    Input depth is expected from Depth Anything V2 (bright = close).
    Output is an RGB normal map encoded as (normal + 1) / 2.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth": ("IMAGE",),
                "depth_scale": ("FLOAT", {
                    "default": 10.0, "min": 0.01, "max": 500.0, "step": 0.5,
                    "tooltip": "Scale factor for depth values before gradient computation. "
                               "Higher = more pronounced normals."
                }),
                "blur_radius": ("INT", {
                    "default": 1, "min": 0, "max": 10, "step": 1,
                    "tooltip": "Gaussian blur radius applied to depth before gradient. "
                               "Smooths noisy depth. 0 = no blur."
                }),
                "detail_boost": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Unsharp-mask strength on depth before normals. Amplifies "
                               "local surface detail (bumps, edges) vs overall slope. "
                               "0 = off, 0.5 = moderate, 1.0 = aggressive."
                }),
                "auto_normalize": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Stretch depth to full [0,1] range before processing. "
                               "Essential when Depth Anything output has narrow dynamic range."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    FUNCTION = "compute"
    CATEGORY = CATEGORY

    def compute(self, depth: torch.Tensor, depth_scale: float, blur_radius: int,
                detail_boost: float, auto_normalize: bool):
        batch_results = []

        for i in range(depth.shape[0]):
            d = depth[i, :, :, 0].cpu().numpy().astype(np.float32)

            # Auto-normalize: stretch depth to full [0, 1] range
            if auto_normalize:
                dmin, dmax = d.min(), d.max()
                if dmax - dmin > 1e-8:
                    d = (d - dmin) / (dmax - dmin)

            # Detail boost: unsharp mask on depth to amplify local surface variation
            if detail_boost > 0:
                # Large-radius blur captures the "overall slope"
                low_freq = _gaussian_blur(d, radius=8)
                # High-frequency detail = original minus low-frequency
                high_freq = d - low_freq
                # Amplify detail and recombine
                d = d + high_freq * detail_boost * 5.0

            # Optional Gaussian blur to smooth noisy depth
            if blur_radius > 0:
                d = _gaussian_blur(d, blur_radius)

            # Scale depth
            d = d * depth_scale

            # Compute screen-space gradients (central differences)
            du = np.zeros_like(d)
            dv = np.zeros_like(d)

            du[:, 1:-1] = (d[:, 2:] - d[:, :-2]) / 2.0
            du[:, 0] = d[:, 1] - d[:, 0]
            du[:, -1] = d[:, -1] - d[:, -2]

            dv[1:-1, :] = (d[2:, :] - d[:-2, :]) / 2.0
            dv[0, :] = d[1, :] - d[0, :]
            dv[-1, :] = d[-1, :] - d[-2, :]

            # Camera-space normal: normalize(-du, -dv, 1)
            # With bright=close depth and screen-y-down convention:
            # - Flat surface: du=0, dv=0 → (0,0,1) pointing at camera ✓
            # - Surface closer on right (du>0): normal tilts left → nx = -du ✓
            # - Surface closer at bottom (dv>0): normal tilts up in screen → ny = -dv ✓
            nx = -du
            ny = -dv
            nz = np.ones_like(d)

            length = np.sqrt(nx*nx + ny*ny + nz*nz)
            length = np.maximum(length, 1e-8)
            nx /= length
            ny /= length
            nz /= length

            n_cam = np.stack([nx, ny, nz], axis=-1)  # (H, W, 3)

            # Rotate to world space
            n_world = n_cam @ _R_CW.T  # (H,W,3) @ (3,3) = (H,W,3)

            # Encode as RGB: (normal + 1) / 2
            normal_rgb = (n_world + 1.0) / 2.0
            normal_rgb = np.clip(normal_rgb, 0.0, 1.0)

            batch_results.append(torch.from_numpy(normal_rgb))

        result = torch.stack(batch_results, dim=0)
        return (result,)


class IsoPositionFromDepth:
    """
    Compute a world-space position map from a depth map using isometric projection.

    Unprojects each pixel through the isometric camera to get world XYZ,
    then normalizes to [0, 1] range. Output RGB = world XYZ.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth": ("IMAGE",),
                "depth_scale": ("FLOAT", {
                    "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01,
                    "tooltip": "Scale factor mapping depth pixel values to world units."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("position_map",)
    FUNCTION = "compute"
    CATEGORY = CATEGORY

    def compute(self, depth: torch.Tensor, depth_scale: float):
        batch_results = []

        for i in range(depth.shape[0]):
            d = depth[i, :, :, 0].cpu().numpy().astype(np.float32)
            h, w = d.shape

            # Screen coordinates normalized to [-0.5, 0.5]
            u = np.linspace(-0.5, 0.5, w, dtype=np.float32)
            v = np.linspace(-0.5, 0.5, h, dtype=np.float32)
            uu, vv = np.meshgrid(u, v)

            # Depth: bright = close. Invert so that 0 = close, 1 = far,
            # then scale to get the "into-screen" distance
            z_cam = (1.0 - d) * depth_scale

            # Camera-space position: (u * right, -v * up, z * forward_into_scene)
            # Screen y down = -camera up, so camera_up_coord = -vv
            # Stack as (right, up, into_scene)
            p_cam = np.stack([uu, -vv, z_cam], axis=-1)  # (H, W, 3)

            # World position: p_world = R_cw @ p_cam
            p_world = p_cam @ _R_CW.T  # (H, W, 3)

            # Normalize each channel to [0, 1] independently
            for c in range(3):
                cmin = p_world[:, :, c].min()
                cmax = p_world[:, :, c].max()
                if cmax - cmin > 1e-8:
                    p_world[:, :, c] = (p_world[:, :, c] - cmin) / (cmax - cmin)
                else:
                    p_world[:, :, c] = 0.5

            p_world = np.clip(p_world, 0.0, 1.0)
            batch_results.append(torch.from_numpy(p_world))

        result = torch.stack(batch_results, dim=0)
        return (result,)


def _gaussian_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Simple separable Gaussian blur without OpenCV dependency."""
    if radius <= 0:
        return img
    # Build 1D kernel
    size = 2 * radius + 1
    sigma = radius / 2.0
    x = np.arange(size, dtype=np.float32) - radius
    kernel = np.exp(-x * x / (2 * sigma * sigma))
    kernel /= kernel.sum()

    # Separable: horizontal then vertical
    from numpy import pad
    padded = pad(img, radius, mode='reflect')
    # Horizontal pass
    h_result = np.zeros_like(padded)
    for k in range(size):
        h_result[:, radius:-radius] += padded[:, k:k + img.shape[1]] * kernel[k]
    # Vertical pass
    result = np.zeros_like(img)
    for k in range(size):
        result += h_result[k:k + img.shape[0], radius:-radius] * kernel[k]
    return result


def build_iso_node_classes() -> tuple[dict, dict]:
    """Return (NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS) for iso nodes."""
    class_mappings = {
        "IsoNormalFromDepth": IsoNormalFromDepth,
        "IsoPositionFromDepth": IsoPositionFromDepth,
    }
    display_name_mappings = {
        "IsoNormalFromDepth": "Iso Normal From Depth",
        "IsoPositionFromDepth": "Iso Position From Depth",
    }
    return class_mappings, display_name_mappings
