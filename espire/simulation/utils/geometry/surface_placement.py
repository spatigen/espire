"""Surface placement and contact analysis utilities for the ESR simulation framework.

This module provides utilities for:
- Analyzing surface contact points and stability
- Computing valid placement positions for objects
- Surface normal and contact force calculations
- Stability analysis for object placement

All functions support physics-based placement analysis for simulation scenarios.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.ndimage import rotate as nd_rotate

from espire.utils.logger import get_logger

try:
    from omni.physx import get_physx_scene_query_interface
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


@dataclass
class SupportSurfaceGrid:
    """Generate a 2‑D occupancy grid on top of a *supporter object* via vertical ray‑casting.

    The grid can later be consumed by various placement planners.
    """

    supporter_prefix: str
    ranges: tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y)
    height: float  # z of supporter top surface
    top_height: float = 1.9  # ray‑cast start height
    grid_resolution: float = 0.005
    debug: bool = False

    WALL_VAL: ClassVar[int] = 128
    SUPPORTER_VAL: ClassVar[int] = 255
    LOGGER = get_logger("SurfacePlacementAlgorithms")

    def __post_init__(self):
        """Initialize derived fields after dataclass creation.

        Calculates start/end coordinates for grid generation based on
        ranges and grid resolution.
        """
        min_x, min_y, max_x, max_y = self.ranges
        self.start_x = min_x + 0.5 * self.grid_resolution
        self.start_y = min_y + 0.5 * self.grid_resolution
        self.end_x = max_x - 0.5 * self.grid_resolution
        self.end_y = max_y - 0.5 * self.grid_resolution

    def build(self) -> np.ndarray:
        """Ray-cast the top surface and returns a uint8 occupancy buffer.

        Performs vertical ray-casting from above the surface to generate
        a 2D occupancy grid showing where objects are located.

        Returns:
            uint8 numpy array where SUPPORTER_VAL indicates the supporter surface,
            WALL_VAL indicates walls, and other values indicate other objects
        """
        total_r = int((self.end_x - self.start_x) / self.grid_resolution + 1)
        total_c = int((self.end_y - self.start_y) / self.grid_resolution + 1)
        buffer = np.zeros((total_r, total_c), dtype=np.uint8)

        physx_q = get_physx_scene_query_interface()
        colors: dict[str, int] = {}
        hit_counts: dict[str, int] | None = {} if self.debug else None

        def _raycast(x: float, y: float):
            origin = [x, y, self.top_height]
            direction = [0, 0, -1]
            hit = physx_q.raycast_closest(origin, direction, self.top_height)
            if not hit:
                return ""
            hit_prim = hit.get("collider") or hit.get("rigidBody") or hit.get("prim")
            if hit_prim is None:
                return ""

            # Normalize to prim path string for prefix checks.
            if hasattr(hit_prim, "pathString"):
                return hit_prim.pathString
            if hasattr(hit_prim, "GetPath"):
                return hit_prim.GetPath().pathString
            return str(hit_prim)

        for r in range(total_r):
            for c in range(total_c):
                x = self.start_x + r * self.grid_resolution
                y = self.start_y + c * self.grid_resolution
                hit_path = _raycast(x, y)
                if hit_counts is not None:
                    count_key = hit_path or "<MISS>"
                    hit_counts[count_key] = hit_counts.get(count_key, 0) + 1

                if hit_path.startswith(self.supporter_prefix):
                    buffer[r, c] = self.SUPPORTER_VAL
                else:
                    # assign unique grayscale for other objects (debug only)
                    if hit_path not in colors:
                        base = random.randint(6, 44) * 5  # 30‑220 spread
                        color = base + (100 if base > 110 else 0)
                        # Store actual uint8 value so it matches the buffer.
                        color = int(np.uint8(color))
                        if color == self.SUPPORTER_VAL:
                            color = max(0, self.SUPPORTER_VAL - 1)
                        colors[hit_path] = color
                    buffer[r, c] = colors[hit_path]

        if self.debug:
            support_count = int(np.count_nonzero(buffer == self.SUPPORTER_VAL))
            other_count = int(buffer.size - support_count)
            self.LOGGER.info(
                "[SupportSurfaceGrid] support=%d other=%d",
                support_count,
                other_count,
            )
            if hit_counts:
                non_supporter = {
                    path: count
                    for path, count in hit_counts.items()
                    if not path.startswith(self.supporter_prefix)
                }
                if non_supporter:
                    top = sorted(
                        non_supporter.items(), key=lambda item: item[1], reverse=True
                    )[:5]
                    self.LOGGER.info(
                        "[SupportSurfaceGrid] non-supporter hits (top %d): %s",
                        len(top),
                        top,
                    )
                else:
                    self.LOGGER.info(
                        "[SupportSurfaceGrid] no non-supporter hits detected"
                    )
            self.LOGGER.info("[SupportSurfaceGrid] colour map: %s", colors)
            show_image = os.environ.get("SURFACE_PLACEMENT_SHOW_IMAGE", "1").lower()
            if show_image not in ("0", "false", "no"):
                self.show_image(buffer)
        return buffer

    def to_physx_pos(self, r: int, c: int):
        """Convert grid coordinates to world position.

        Args:
            r: Row index in grid
            c: Column index in grid

        Returns:
            tuple of (x, y, z) world coordinates
        """
        return (
            self.start_x + r * self.grid_resolution,
            self.start_y + c * self.grid_resolution,
            self.height,
        )

    def mask_to_world_coords(self, mask: np.ndarray):
        """Convert boolean mask to world coordinates.

        Args:
            mask: Boolean numpy array indicating valid positions

        Returns:
            tuple of (success, coordinates) where coordinates is a list
            of (x, y, z) tuples if successful, None otherwise
        """
        rows, cols = np.where(mask)
        if rows.size == 0:
            return False, None

        coords = [self.to_physx_pos(r, c) for r, c in zip(rows, cols)]
        return True, coords

    @staticmethod
    def show_image(arr, highlight: np.ndarray | None = None):
        """Display an array as an image for debugging.

        Args:
            arr: Array to display
            highlight: Coordinates to highlight in red (np.ndarray | None)
        """
        if highlight is not None:
            vis = np.stack([arr] * 3, axis=-1)
            vis[highlight[:, 0], highlight[:, 1]] = [255, 0, 0]
            plt.imshow(vis)
        else:
            plt.imshow(arr, cmap="gray", interpolation="nearest")
        plt.show()


# -------------------------------------------------------------------------
# Placement planners
# -------------------------------------------------------------------------
class SurfacePlacementPlanner:
    """Plan object placement positions given a SupportSurfaceGrid.

    This class provides algorithms for finding valid placement positions
    for objects on supporter surfaces, considering constraints like
    minimum distances and border clearances.
    """

    def __init__(
        self,
        min_obj_distance: tuple[float, float],
        min_dist_to_border: float = 0.05,
        vertical_offset: float = 0.01,
    ):
        """Initialize the placement planner.

        Args:
            min_obj_distance: Minimum distance between objects (dx, dy) in meters
            min_dist_to_border: Minimum distance from surface border in meters
            vertical_offset: Vertical offset above surface in meters
        """
        self.min_obj_distance = min_obj_distance
        self.min_dist_to_border = min_dist_to_border
        self.vertical_offset = vertical_offset

    def place_rotated_box(
        self,
        surface: "SupportSurfaceGrid",
        size: tuple[float, float],  # (width, depth) in meters
        angle_deg: float,  # CCW about +z
    ):
        """Find feasible placement positions for a rotated box.

        Args:
            surface: SupportSurfaceGrid representing the placement surface
            size: Box dimensions (width, depth) in meters
            angle_deg: Rotation angle in degrees (counter-clockwise about +z)

        Returns:
            tuple of (success, positions) where positions is a list of
            (x, y, z) world coordinates if successful, None otherwise

        Logic:
        1) Construct self-rotated footprint (no enlargement)
        2) Expansion only for "distance from other objects": dilate self footprint by outside_border(x,y)
        3) Feasible area = support surface erosion(expanded self) ∧ non-occupied ¬dilation(occupied, expanded self)
        4) End clipping: if r/c too close to edges (less than r_half/c_half + t or greater than max - r_half/c_half - t) set to False
        """
        # 1) Get support surface & occupancy
        buf = surface.build()
        support = buf == surface.SUPPORTER_VAL
        # treat other hits/misses as occupied, avoid intersection with them
        occupied = ~support

        # 2) Self footprint
        w_half = math.ceil(size[0] / surface.grid_resolution / 2)
        d_half = math.ceil(size[1] / surface.grid_resolution / 2)
        rect = np.ones((2 * w_half + 1, 2 * d_half + 1), dtype=np.uint8)

        rot_struct = nd_rotate(rect, angle_deg, reshape=True, order=0) > 0
        rot_struct = binary_dilation(rot_struct, iterations=1)  # dilate for safety
        r_half = rot_struct.shape[0] // 2  # half size after rotation
        c_half = rot_struct.shape[1] // 2

        # 3) Expansion only for "object-object distance": make "self" fatter
        bx = max(0, math.ceil(self.min_obj_distance[0] / surface.grid_resolution))
        by = max(0, math.ceil(self.min_obj_distance[1] / surface.grid_resolution))
        if bx or by:
            border_kernel = np.ones((2 * bx + 1, 2 * by + 1), dtype=bool)
            enlarged_struct = binary_dilation(rot_struct, structure=border_kernel)
        else:
            enlarged_struct = rot_struct

        # 4) Candidate area: can fully fit on support surface (no boundary contact), and no intersection with occupied
        candidates = binary_erosion(
            support, structure=enlarged_struct, border_value=0
        )
        forbidden = binary_dilation(occupied, structure=enlarged_struct)
        mask = candidates & (~forbidden)

        # 5) End clipping: by index threshold t (in "grid" units)
        t = math.ceil(self.min_dist_to_border / surface.grid_resolution)
        max_r, max_c = mask.shape[0] - 1, mask.shape[1] - 1
        rows, cols = np.where(mask)
        # Row direction: valid condition r ∈ [r_half + tx, max_r - r_half - tx]
        r_min = r_half + t
        r_max = max_r - r_half - t + 1  # +1 for inclusive
        # Column direction: valid condition c ∈ [c_half + ty, max_c - c_half - ty]
        c_min = c_half + t
        c_max = max_c - c_half - t + 1  # +1 for inclusive

        # Batch clip directly on mask
        bad = (rows < r_min) | (rows > r_max) | (cols < c_min) | (cols > c_max)
        if bad.any():
            mask[rows[bad], cols[bad]] = False

        if surface.debug:
            surface.show_image(mask.astype(np.uint8) * 255)

        # Return world coordinates (lift by vertical_offset)
        ok, coords = surface.mask_to_world_coords(mask)
        if not ok:
            return False, None
        coords = [(x, y, z + self.vertical_offset) for (x, y, z) in coords]
        return True, coords

    def place_circle(self, surface: SupportSurfaceGrid, radius: float):
        """Find feasible placement positions for a circular object.

        Args:
            surface: SupportSurfaceGrid representing the placement surface
            radius: Radius of the circular object in meters

        Returns:
            tuple of (success, positions) where positions is a list of
            (x, y, z) world coordinates if successful, None otherwise
        """
        buf = surface.build()
        grid_border = int(max(self.min_obj_distance) / surface.grid_resolution)
        buf = np.pad(
            buf,
            pad_width=max(1, grid_border - 2),
            mode="constant",
            constant_values=SupportSurfaceGrid.SUPPORTER_VAL,
        )

        grid_r = int(radius / surface.grid_resolution) + grid_border
        y, x = np.ogrid[-grid_r : grid_r + 1, -grid_r : grid_r + 1]
        struct = (x**2 + y**2) <= grid_r**2
        mask = binary_erosion(buf == SupportSurfaceGrid.SUPPORTER_VAL, structure=struct)
        if surface.debug:
            SupportSurfaceGrid.show_image(mask.astype(np.uint8) * 255)
        return self._mask_to_world_coords(surface, mask)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _mask_to_world_coords(self, surface: SupportSurfaceGrid, mask):
        """Convert mask to world coordinates with vertical offset.

        Args:
            surface: SupportSurfaceGrid object
            mask: Boolean mask indicating valid positions

        Returns:
            tuple of (success, coordinates) with vertical offset applied
        """
        non_empty, coords = surface.mask_to_world_coords(mask)
        if not non_empty:
            return False, None
        coords = torch.tensor(coords, dtype=torch.float32) + torch.tensor(
            (0, 0, self.vertical_offset)
        )
        return True, coords.tolist()
