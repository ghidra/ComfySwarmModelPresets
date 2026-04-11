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
                    "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01,
                    "tooltip": "Scale factor for depth values before gradient computation. "
                               "Higher = more pronounced normals."
                }),
                "blur_radius": ("INT", {
                    "default": 1, "min": 0, "max": 10, "step": 1,
                    "tooltip": "Gaussian blur radius applied to depth before gradient. "
                               "Smooths noisy depth. 0 = no blur."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    FUNCTION = "compute"
    CATEGORY = CATEGORY

    def compute(self, depth: torch.Tensor, depth_scale: float, blur_radius: int):
        # depth shape: (B, H, W, C) — ComfyUI IMAGE format
        # Take first channel as the depth value
        batch_results = []

        for i in range(depth.shape[0]):
            d = depth[i, :, :, 0].cpu().numpy().astype(np.float32)

            # Optional Gaussian blur to smooth noisy depth
            if blur_radius > 0:
                d = _gaussian_blur(d, blur_radius)

            # Scale depth
            d = d * depth_scale

            h, w = d.shape

            # Compute screen-space gradients (Sobel-like central differences)
            # dD/du (horizontal) and dD/dv (vertical)
            # u = right in screen, v = down in screen
            du = np.zeros_like(d)
            dv = np.zeros_like(d)

            # Central differences, forward/backward at edges
            du[:, 1:-1] = (d[:, 2:] - d[:, :-2]) / 2.0
            du[:, 0] = d[:, 1] - d[:, 0]
            du[:, -1] = d[:, -1] - d[:, -2]

            dv[1:-1, :] = (d[2:, :] - d[:-2, :]) / 2.0
            dv[0, :] = d[1, :] - d[0, :]
            dv[-1, :] = d[-1, :] - d[-2, :]

            # Camera-space normal: n_cam = normalize(-dD/du, dD/dv, 1)
            # Sign convention: Depth Anything bright=close (larger value = closer)
            # -dD/du: positive depth gradient to right means surface tilts away → normal points left
            # dD/dv: screen v is down, but we want up component, and depth increases toward camera
            #   so positive dv means surface tilts down → normal tilts up (positive camera-up)
            #   Wait — let's be precise:
            #   Camera coords: u=right, v=up, w=into screen (away from camera)
            #   Screen: x=right (u), y=down (-v)
            #   depth = distance along -w (bright=close = small w)
            #   For a surface point, the tangent in u-direction: (1, 0, -dD/du)
            #   Tangent in v-direction: (0, 1, dD/dv_screen) but v_screen = -v_cam
            #   Actually let's just use: screen y goes down = -camera_up
            #   So dD/dy_screen = -dD/dv_cam
            #
            #   Tangent_u = (1, 0, -du) in (right, up, -forward) basis
            #   Tangent_v_screen = (0, -1, -dv) — screen y down
            #   Normal = Tu × Tv_screen = (1,0,-du) × (0,-1,-dv)
            #     = (0*(-dv) - (-du)*(-1),  (-du)*0 - 1*(-dv),  1*(-1) - 0*0)
            #     = (-du, dv, -1)
            #   Flip to point toward camera (positive z in camera = toward camera):
            #     (du, -dv, 1)
            #
            # But Depth Anything: bright = close = SMALL depth-along-view-direction
            # So our 'd' is inverted: high value = close = low actual depth
            # Gradients of d: positive du means "gets closer to the right"
            # For actual depth (small = close): actual_depth ~ (1 - d) or (-d)
            # So actual depth gradients are -du, -dv
            # Normal from actual depth: (actual_du, -actual_dv, 1) = (-du, dv, 1)
            # Hmm, let me just think about it geometrically:
            #
            # For an isometric view looking down from top-right:
            # A flat floor should give normals pointing straight at camera = (0,0,1) in camera space
            # A wall facing right in screen should have normal pointing right = (1,0,0) in camera space
            #
            # With bright=close depth:
            # - Flat surface: du=0, dv=0 → normal should be (0,0,1) ✓ for any formula with z=1
            # - Surface tilting toward camera on the right: du > 0 (brighter on right)
            #   This surface faces more leftward → normal.x < 0 → use -du for x
            #
            # Camera-space normal = normalize(-du, -dv, 1)
            # Wait, for dv: surface tilting toward camera on bottom of screen:
            #   dv > 0 (brighter at bottom, since screen y increases downward)
            #   Surface faces upward in screen → normal.y > 0 in camera up
            #   Screen down = -camera_up, so dv_screen positive = camera_up negative
            #   But the depth gets brighter (closer) going down, so the surface leans toward camera
            #   going down → normal in camera-up direction should be negative (tilts down)
            #   → use -dv for camera-up component
            #
            # Final: n_cam = normalize(-du, -dv, 1) where dv is computed along screen-y-down

            nx = -du
            ny = -dv  # screen y is down, this gives camera-up component
            nz = np.ones_like(d)

            # Normalize
            length = np.sqrt(nx*nx + ny*ny + nz*nz)
            length = np.maximum(length, 1e-8)
            nx /= length
            ny /= length
            nz /= length

            # Camera-space normal as column vectors: shape (H, W, 3)
            # Columns of n_cam: (right, up, -forward_into_scene)
            n_cam = np.stack([nx, ny, nz], axis=-1)  # (H, W, 3)

            # Rotate to world space: n_world = R_cw @ n_cam
            # R_cw rows map camera axes to world axes
            n_world = n_cam @ _R_CW.T  # (H,W,3) @ (3,3) = (H,W,3)

            # Encode as RGB: (normal + 1) / 2
            normal_rgb = (n_world + 1.0) / 2.0
            normal_rgb = np.clip(normal_rgb, 0.0, 1.0)

            batch_results.append(torch.from_numpy(normal_rgb))

        result = torch.stack(batch_results, dim=0)  # (B, H, W, 3)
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
