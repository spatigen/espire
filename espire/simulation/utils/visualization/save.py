"""Visualization and image saving utilities for the ESR simulation framework.

This module provides utilities for:
- Saving simulation observations as images
- Converting observation data to various image formats
- Managing output directories for visualization data

All functions support both RGB and depth image formats with proper metadata handling.
"""

from pathlib import Path
from time import time
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

# Depth processing constants
TIMESTAMP_MULTIPLIER = 1000
DEPTH_MIN = 0.0
DEPTH_MAX = 10.0
DEPTH_NORMALIZATION_EPSILON = 1e-5
COLOR_SCALE_FACTOR = 255


def save_obs_as_image(
    dir_path: str | Path, obs: dict[str, Any], prefix: str | None = None
) -> None:
    """Save observation data as image files.

    Saves RGBA image as PNG and depth data as both NPY and colored PNG.
    The depth image is normalized and colored using the inferno colormap.

    Args:
        dir_path: Directory path to save the observation files
        obs: Dictionary containing observation data with keys 'rgba' and 'depth'
        prefix: Filename prefix (str | None). If None, uses timestamp
    """
    if prefix is None:
        prefix = str(int(time() * TIMESTAMP_MULTIPLIER))
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    rgba = obs["rgba"]
    Image.fromarray(rgba).save(dir_path / f"{prefix}_rgba.png")
    depth = obs["depth"]
    np.save(dir_path / f"{prefix}_depth.npy", depth)

    # optional: save depth as a colored image
    depth_min = DEPTH_MIN
    depth_max = DEPTH_MAX
    depth_clip = np.clip(depth, depth_min, depth_max)
    depth_norm = (depth_clip - depth_min) / (
        depth_max - depth_min + DEPTH_NORMALIZATION_EPSILON
    )
    colored = plt.cm.inferno(depth_norm)[:, :, :3]  # Drop alpha
    colored_img = (colored * COLOR_SCALE_FACTOR).astype(np.uint8)
    Image.fromarray(colored_img).save(dir_path / f"{prefix}_depth.png")


def save_obs_raw(dir_path, obs: dict, prefix=None):
    """Save observation data as raw numpy arrays.

    Saves both RGBA and depth data as NPY files for later processing.

    Args:
        dir_path: Directory path to save the observation files
        obs: Dictionary containing observation data with keys 'rgba' and 'depth'
        prefix: Filename prefix (str | None). If None, uses timestamp
    """
    if prefix is None:
        prefix = str(int(time() * TIMESTAMP_MULTIPLIER))
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    rgba = obs["rgba"]
    np.save(dir_path / f"{prefix}_rgba.npy", rgba)
    depth = obs["depth"]
    np.save(dir_path / f"{prefix}_depth.npy", depth)
