"""Task utility helpers for encoding, ids, and geometric sampling."""

import hashlib
import math
import os
import re
import socket
import time
from itertools import count
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.random import PCG64, Generator
from scipy.spatial.transform import Rotation as R
from scipy.stats import qmc

from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.utils.logger import get_logger

LOGGER = get_logger(__name__)

_UID_SEQ = count(1)
_UID_SAFE_PATTERN = re.compile(r"[^A-Za-z0-9._+\-]+")


# ================================
# Encoding helpers
# ================================


def encode_color_png_rgb(img: np.ndarray) -> bytes:
    """Encode an RGB or RGBA image as PNG bytes.

    Args:
        img: ``H x W x C`` uint8 image array with 3 or 4 channels.

    Returns:
        PNG-encoded image bytes in RGB order.
    """
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError("img must be H,W,3 or H,W,4 uint8")

    img = np.asarray(img, dtype=np.uint8)
    if img.shape[2] == 4:
        img = img[:, :, :3]

    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return enc.tobytes()


def decode_color_png_rgb(png_bytes: bytes) -> np.ndarray:
    """Decode PNG bytes into an RGB uint8 image.

    Args:
        png_bytes: PNG-encoded image bytes.

    Returns:
        Decoded RGB uint8 image array.
    """
    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("cv2.imdecode failed")

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        raise RuntimeError("unexpected channels")
    return img


def encode_depth_rawf32(depth_m: np.ndarray) -> bytes:
    """Encode a depth map as raw float32 bytes.

    Args:
        depth_m: Depth map in meters.

    Returns:
        Little-endian float32 byte payload.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    return d.tobytes()


def decode_depth_rawf32(b: bytes, shape) -> np.ndarray:
    """Decode raw float32 depth bytes.

    Args:
        b: Raw float32 byte payload.
        shape: Output depth-map shape.

    Returns:
        Depth map reshaped to the requested dimensions.
    """
    arr = np.frombuffer(b, dtype=np.float32)
    return arr.reshape(shape)


def encode_mat_f32(arr: np.ndarray) -> bytes:
    """Encode a float32 matrix as raw bytes.

    Args:
        arr: Float matrix to encode.

    Returns:
        Little-endian float32 byte payload.
    """
    a = np.asarray(arr, dtype=np.float32)
    return a.tobytes()


def decode_mat_f32(b: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Decode raw bytes into a float32 matrix.

    Args:
        b: Raw float32 byte payload.
        shape: Output matrix shape.

    Returns:
        Decoded float32 matrix.
    """
    arr = np.frombuffer(b, dtype=np.float32)
    return arr.reshape(shape)


# ================================
# Sampling helpers
# ================================


def _sphere_box_intersection_bbox(
    c_local: np.ndarray, he: tuple[float, float, float], r: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (lo, hi) of *open* intersection (strict interior) or **None**."""
    dx = max(abs(c_local[0]) - he[0], 0.0)
    dy = max(abs(c_local[1]) - he[1], 0.0)
    dz = max(abs(c_local[2]) - he[2], 0.0)
    if dx * dx + dy * dy + dz * dz >= r * r:  # ≥ → touches counts as empty
        return None

    lo = np.maximum(-np.asarray(he), c_local - r)
    hi = np.minimum(np.asarray(he), c_local + r)

    # zero‑width interval means only touching → treat as empty
    if np.any(hi <= lo):
        return None

    return lo, hi


def sample_from_box(
    box_center: np.ndarray,
    box_axes: R,
    box_half_extent: tuple[float, float, float],
    num_points: int = 100,
    *,
    method: Literal["uniform", "halton"] = "uniform",
    rng: Generator | None = None,
) -> list[np.ndarray]:
    """Sample world-frame points inside an oriented box.

    Args:
        box_center: Box center in world coordinates.
        box_axes: Box rotation.
        box_half_extent: Half extents along local box axes.
        num_points: Number of points to sample.
        method: Sampling method.
        rng: Optional random generator.

    Returns:
        Sampled world-frame points inside the box.
    """
    rng = rng or Generator(PCG64())
    half_extent = np.asarray(box_half_extent)

    def _draw(n: int) -> np.ndarray:
        """Draw local-frame samples inside [-h, h] using the chosen sequence."""
        if method == "uniform":
            u = rng.random((n, 3))
        elif method == "halton":
            u = qmc.Halton(d=3, scramble=True).random(n)
        else:
            raise ValueError("method must be 'uniform' or 'halton'")
        return -half_extent + 2 * half_extent * u  # scale from [-h, h]

    pts_local = _draw(num_points)
    pts_world = box_axes.apply(pts_local) + box_center
    return [row for row in pts_world]


def sample_intersecting_from_box_and_sphere(
    box_center: np.ndarray,
    box_axes: R,
    box_half_extent: tuple[float, float, float],
    sphere_center: np.ndarray,
    sphere_radius: float,
    num_points: int = 10,
    *,
    method: Literal["uniform", "halton"] = "uniform",
    safety_factor: float = 2.0,
    max_draws: int = 100_000,
    rng: Generator | None = None,
) -> list[np.ndarray]:
    """Sample points inside the intersection of a box and a sphere.

    Args:
        box_center: Box center in world coordinates.
        box_axes: Box rotation.
        box_half_extent: Half extents along local box axes.
        sphere_center: Sphere center in world coordinates.
        sphere_radius: Sphere radius in meters.
        num_points: Number of points to sample.
        method: Sampling method.
        safety_factor: Oversampling factor for rejection sampling.
        max_draws: Maximum number of random draws.
        rng: Optional random generator.

    Returns:
        Sampled world-frame points inside the intersection volume.
    """
    rng = rng or Generator(PCG64())

    centre_local = box_axes.inv().apply(sphere_center - box_center)
    bbox = _sphere_box_intersection_bbox(centre_local, box_half_extent, sphere_radius)
    if bbox is None:
        return []
    lo, hi = bbox
    side = hi - lo

    V_sphere = 4.0 / 3.0 * math.pi * sphere_radius**3
    V_bbox = np.prod(side)
    p_accept = min(1.0, V_sphere / V_bbox)

    draws_left = max_draws
    pts_local_list: list[np.ndarray] = []

    def _draw(n: int) -> np.ndarray:
        """Draw local-frame samples from the bounding box of the intersection."""
        if method == "uniform":
            u = rng.random((n, 3))
        elif method == "halton":
            u = qmc.Halton(d=3, scramble=True).random(n)
        else:
            raise ValueError("method must be 'uniform' or 'halton'")
        return lo + u * side

    initial_draws = min(
        draws_left, int(math.ceil(num_points / p_accept * safety_factor))
    )
    cand = _draw(initial_draws)
    draws_left -= initial_draws

    vec = cand - centre_local
    mask = np.einsum("ij,ij->i", vec, vec) < sphere_radius**2  # strict interior
    pts_local_list.append(cand[mask])

    while sum(len(a) for a in pts_local_list) < num_points and draws_left > 0:
        batch = min(draws_left, num_points)
        cand = _draw(batch)
        draws_left -= batch
        vec = cand - centre_local
        mask = np.einsum("ij,ij->i", vec, vec) < sphere_radius**2
        if mask.any():
            pts_local_list.append(cand[mask])

    if not pts_local_list:
        return []

    pts_local = np.vstack(pts_local_list)[:num_points]
    pts_world = box_axes.apply(pts_local) + box_center

    return [row for row in pts_world]  # Each row is still ndarray (3,)


# ================================
# Shelf split state helpers
# ================================


def _panel_borders(panel: ShelfSpace) -> list[float] | None:
    """Return cached subdivision borders for a panel, if any."""
    borders = panel._subdiv_positions_local
    if borders is None:
        return None
    values = [float(b) for b in borders]
    if len(values) < 2:
        return None
    return values


def capture_split_state(
    env: StudyRoomEnv, *, split_type: str | None = None
) -> dict[str, Any] | None:
    """Serialize the current shelf split layout.

    Args:
        env: Study-room environment to query.
        split_type: Optional split-type label to persist.

    Returns:
        Serialized split-state payload, or ``None`` when unavailable.
    """
    shelf = env.shelf
    if shelf is None:
        return None

    panels: list[dict[str, Any]] = []
    for cell in shelf.cells:
        if cell.cell_type != "panel":
            continue
        borders = _panel_borders(cell)
        if not borders:
            continue
        panels.append(
            {
                "name": cell.name,
                "row_idx": list(cell.row_idx),
                "col_idx": list(cell.col_idx),
                "borders": borders,
            }
        )

    if not panels:
        return None

    state: dict[str, Any] = {"panels": panels}
    if split_type:
        state["split_type"] = split_type
    return state


def apply_split_state(
    env: StudyRoomEnv, split_state: dict[str, Any] | None
) -> list[ShelfSpace] | None:
    """Restore a shelf split layout from serialized state.

    Args:
        env: Study-room environment to update.
        split_state: Serialized split-state payload.

    Returns:
        Restored shelf spaces, or ``None`` when restoration fails.
    """
    if not split_state:
        return None

    shelf = env.shelf
    if shelf is None:
        return None

    panels_info = split_state.get("panels") if isinstance(split_state, dict) else None
    if not panels_info:
        return None

    panel_map = {
        c.name: c for c in shelf.cells if c.cell_type == "panel"
    }

    applied = False
    for info in panels_info:
        name = info.get("name")
        borders = info.get("borders") or []
        panel = panel_map.get(name)
        if panel is None or len(borders) < 2:
            continue

        segments = []
        for left, right in zip(borders[:-1], borders[1:]):
            left_f, right_f = float(left), float(right)
            if right_f - left_f <= 0:
                continue
            segments.append((left_f, right_f))
        if not segments:
            continue

        try:
            panel.virtual_sub_cells = []
            panel.subdivide_by_segments(segments)
            applied = True
        except Exception as exc:  # pragma: no cover - defensive logging
            LOGGER.warning("Failed to restore split for panel %s: %s", name, exc)

    units: list[ShelfSpace] = []
    for cell in shelf.cells:
        if cell.cell_type == "panel" and cell.virtual_sub_cells:
            units.extend(cell.virtual_sub_cells)
        else:
            units.append(cell)

    if applied:
        setattr(env, "_split_cache", units)
        split_type = split_state.get("split_type")
        if split_type is not None:
            setattr(env, "_split_type_cache", split_type)
        return units

    return None


# ================================
# Path helpers
# ================================


def path_to_uid(path: str | Path) -> str:
    """Generate a deterministic identifier from a path.

    Args:
        path: Path-like value to normalize and hash.

    Returns:
        Deterministic short identifier for the path.
    """
    p = str(Path(path).as_posix())  # Normalize
    return hashlib.sha1(p.encode("utf-8")).hexdigest()[:16]


def _sanitize_uid_component(text: str) -> str:
    """Keep UID-safe characters while preserving readability."""
    safe = _UID_SAFE_PATTERN.sub("_", text.strip())
    safe = safe.strip("._-")
    return safe or "unknown"


def _scene_id_from_ref(scene_ref: str | Path) -> str:
    """Extract the scene id from a scene path/reference."""
    return _sanitize_uid_component(Path(scene_ref).stem)


def _resolve_node_tag() -> str:
    """Resolve a stable machine tag for UID generation."""
    raw = os.getenv("TASK_UID_NODE") or socket.gethostname()
    short_hash = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]
    return f"{_sanitize_uid_component(raw)}-{short_hash}"


def build_task_key(
    template_id: str,
    task_num: int,
    scene_ref: str | Path,
) -> str:
    """Build a readable deterministic task key.

    Args:
        template_id: Template identifier.
        task_num: Per-template task index.
        scene_ref: Scene reference path or name.

    Returns:
        Deterministic task key string.
    """
    template_key = str(template_id).strip() or "unknown"
    scene_id = _scene_id_from_ref(scene_ref)
    return f"{template_key}__{int(task_num):05d}__{scene_id}"


def build_task_uid(task_key: str) -> str:
    """Build a globally unique task UID.

    Args:
        task_key: Deterministic task key prefix.

    Returns:
        Globally unique task identifier.
    """
    node_tag = _resolve_node_tag()
    ts_ns_hex = f"{time.time_ns():x}"
    pid_hex = f"{os.getpid():x}"
    seq_hex = f"{next(_UID_SEQ):x}"
    return f"{task_key}__{node_tag}__{ts_ns_hex}__{pid_hex}__{seq_hex}"
