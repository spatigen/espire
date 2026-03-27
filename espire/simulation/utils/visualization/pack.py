"""Image and matrix packing helpers for visualization protocols."""

from typing import Any
import cv2
import numpy as np


# ---------- Encoding helpers (fixed protocol) ----------


def encode_color_png(rgba: np.ndarray) -> bytes:
    """Encode an RGB or RGBA uint8 image to PNG bytes.

    Input must be HxWx3 or HxWx4 in RGB(A) order.
    """
    img = np.asarray(rgba)
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError("rgba must be HxWx3 or HxWx4, dtype=uint8")
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    ok, enc = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("cv2.imencode(.png) failed")
    return enc.tobytes()


def encode_depth_png16(
    depth_m: np.ndarray, *, scale: float = 1000.0, bias: float = 0.0
) -> bytes:
    """
    Encode float32 depth in meters to 16-bit PNG bytes.

    Formula: png16 = clip((depth_m - bias) * scale, 0, 65535).astype(uint16)
    """
    d = np.asarray(depth_m, dtype=np.float32)
    d16 = np.clip((d - bias) * scale, 0.0, 65535.0).astype(np.uint16)
    ok, enc = cv2.imencode(".png", d16)
    if not ok:
        raise RuntimeError("encode depth png16 failed")
    return enc.tobytes()


def encode_seg_png16(seg: np.ndarray) -> bytes:
    """Encode integer segmentation labels to 16-bit PNG bytes."""
    s = np.asarray(seg)
    if not np.issubdtype(s.dtype, np.integer):
        raise ValueError("segmentation must be integer dtype")
    if s.dtype != np.uint16:
        s = s.astype(np.uint16, copy=False)
    ok, enc = cv2.imencode(".png", s)
    if not ok:
        raise RuntimeError("encode seg png16 failed")
    return enc.tobytes()


# ---------- Matrix packing (fixed protocol) ----------


def pack_intrinsics_and_extrinsics(K: np.ndarray, T_wc: np.ndarray) -> dict:
    """
    Pack K (3x3) and T_wc (4x4) into protocol fields.

      K:   {"fmt":"rawf32","shape":[3,3], "data": bytes}
      T_wc:{"fmt":"rawf32","shape":[4,4], "data": bytes}
    """
    return {
        "K": {
            "fmt": "rawf32",
            "shape": [3, 3],
            "data": np.asarray(K, dtype=np.float32).tobytes(),
        },
        "T_wc": {
            "fmt": "rawf32",
            "shape": [4, 4],
            "data": np.asarray(T_wc, dtype=np.float32).tobytes(),
        },
    }


# ---------- Packer for get_observations() output ----------


def _pack_rawf32(mat: np.ndarray, shape: tuple[int, ...]) -> dict:
    m = np.asarray(mat, dtype=np.float32)
    if m.shape != shape:
        raise ValueError(f"matrix has shape {m.shape}, expected {shape}")
    return {"fmt": "rawf32", "shape": list(shape), "data": m.tobytes()}


def pack_observations_for_protocol(
    raw_obs: dict[str, dict[str, Any]],
    *,
    depth_scale: float = 1000.0,
    depth_bias: float = 0.0,
) -> dict[str, dict[str, Any]]:
    """
    Format-only packer for get_observations() output you have already augmented.

    Per camera, accepted raw fields and how they are packed:
      - "rgba": uint8 HxWx{3,4}  -> {"fmt":"png","data":...}          (optional)
      - "depth": float32 HxW     -> {"fmt":"png16","scale","bias","data"} (REQUIRED)
      - "masked": uint8 HxWx{3,4}-> {"fmt":"png","data":...}          (optional)
      - "segmentation": any      -> DROPPED (not included in protocol)
      - "K": (3,3) float32/float -> {"fmt":"rawf32","shape":[3,3],"data"} (optional)
      - "T_wc": (4,4) float32    -> {"fmt":"rawf32","shape":[4,4],"data"} (optional)

    This function does not generate overlays or parameters; it only encodes.
    """
    packed: dict[str, dict[str, Any]] = {}

    for cam_name, cam_obs in raw_obs.items():
        entry: dict[str, Any] = {}

        if "rgba" in cam_obs and cam_obs["rgba"] is not None:
            entry["rgba"] = {"fmt": "png", "data": encode_color_png(cam_obs["rgba"])}

        if "depth" not in cam_obs or cam_obs["depth"] is None:
            raise ValueError(
                f"'depth' is required for camera '{cam_name}' but missing/None"
            )
        entry["depth"] = {
            "fmt": "png16",
            "scale": float(depth_scale),
            "bias": float(depth_bias),
            "data": encode_depth_png16(
                cam_obs["depth"], scale=depth_scale, bias=depth_bias
            ),
        }

        if "masked" in cam_obs and cam_obs["masked"] is not None:
            entry["masked"] = {
                "fmt": "png",
                "data": encode_color_png(cam_obs["masked"]),
            }

        # intrinsics/extrinsics (optional if you already inserted them)
        if "K" in cam_obs and cam_obs["K"] is not None:
            entry["K"] = _pack_rawf32(cam_obs["K"], (3, 3))
        if "T_wc" in cam_obs and cam_obs["T_wc"] is not None:
            entry["T_wc"] = _pack_rawf32(cam_obs["T_wc"], (4, 4))

        packed[cam_name] = entry

    return packed
