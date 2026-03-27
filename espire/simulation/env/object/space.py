"""Shelf-space objects and subdivision helpers."""

import os
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.simulation.env.core.object import GroundableBox
from espire.simulation.env.object.book import Book
from espire.simulation.utils.geometry.spatial_transform import (
    OrientedBBox,
    axes_to_rotation,
)

try:
    from isaacsim.core.api.objects import VisualCuboid
    from isaacsim.core.prims import SingleGeometryPrim
    from isaacsim.core.utils.bounds import compute_aabb, create_bbox_cache
    from isaacsim.core.utils.prims import set_prim_visibility
    from isaacsim.core.utils.semantics import add_update_semantics
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e

CellType = Literal["cell", "panel", "virtual"]


class ShelfSpace(VisualCuboid, GroundableBox):
    """A shelf cell object representing empty space on a bookshelf.

    This class represents an empty space or "zoom" on a bookshelf where
    books can be placed. It manages the spatial properties and placement
    logic for shelf spaces.
    """

    PLACED_THRESHOLD = 0.8

    def __init__(
        self,
        prim_path,
        row_range,
        col_range,
        name="visual_cube",
        position=None,
        translation=None,
        orientation=None,
        scale=None,
        visible=None,
        color=None,
        size=None,
        has_ceiling=True,
        visual_material=None,
        facing=None,
        cell_type: CellType = "cell",
    ):
        """Initialize a shelf cell object.

        Args:
            prim_path: USD primitive path for the cell object
            row_range: tuple of (min_row, max_row) indices this cell covers
            col_range: tuple of (min_col, max_col) indices this cell covers
            name: Name identifier for the cell object
            position: 3D position coordinates [x, y, z]
            translation: Alternative position specification
            orientation: Quaternion orientation [w, x, y, z]
            scale: Scale factors for [x, y, z] axes
            visible: Whether the cell should be visible
            color: RGB color values
            size: Size parameter (alternative to scale)
            has_ceiling: Whether this cell has a ceiling above it
            visual_material: Visual material for rendering
            facing: Direction the cell is facing
        """
        super().__init__(
            prim_path,
            name,
            position,
            translation,
            orientation,
            scale,
            visible,
            color,
            size,
            visual_material,
        )
        self.row_idx: tuple[int, int] = row_range
        self.col_idx: tuple[int, int] = col_range
        self.has_ceiling = has_ceiling
        self.depth: float = scale[0]
        self.width: float = scale[1]
        self.height: float = scale[2]
        self.center = None
        self.facing: np.ndarray = facing
        add_update_semantics(self.prim, self.name)

        self._subdiv_positions_local = None
        self.virtual_sub_cells: list[ShelfSpace] = []
        self.cell_type: CellType = cell_type
        self.parent: ShelfSpace | None = None


    def get_name(self) -> str:
        """Get the name of the shelf cell.

        Returns:
            Name string of the shelf cell
        """
        return self.name

    def __repr__(self):
        """Get string representation of the shelf cell.

        Returns:
            String representation
        """
        return f"Space({self.name})"

    def placeable(self, book: Book):
        """Check if a book can be placed in this space.

        Args:
            book: Book object to check placement for

        Returns:
            True if book can be placed, False otherwise

        Raises:
            NotImplementedError: This method must be implemented by subclasses
        """
        raise NotImplementedError()

    def get_aabb(self) -> tuple[float, float, float, float, float, float]:
        """Get the axis-aligned bounding box of the shelf cell.

        AABB is used because arbitrary rotation is not supported in this version.
        Handles facing direction adjustments for proper bounding box calculation.

        Returns:
            tuple of (min_x, min_y, min_z, max_x, max_y, max_z)
        """
        if self.facing is None:
            bbox_cache = create_bbox_cache()
            return compute_aabb(bbox_cache, self.prim_path)

        # HACK: avoid computation issue
        pos, _ = self.get_world_pose()
        if abs(self.facing[0]) > 0.5:
            x_min, x_max = (
                pos[0] - self.depth / 2,
                pos[0] + self.depth / 2,
            )
            y_min, y_max = (
                pos[1] - self.width / 2,
                pos[1] + self.width / 2,
            )
            z_min, z_max = (
                pos[2] - self.height / 2,
                pos[2] + self.height / 2,
            )
        else:
            x_min, x_max = (
                pos[0] - self.width / 2,
                pos[0] + self.width / 2,
            )
            y_min, y_max = (
                pos[1] - self.depth / 2,
                pos[1] + self.depth / 2,
            )
            z_min, z_max = (
                pos[2] - self.height / 2,
                pos[2] + self.height / 2,
            )
        return x_min, y_min, z_min, x_max, y_max, z_max

    def get_obb(self) -> OrientedBBox:
        """Get the oriented bounding box of the shelf cell.

        Returns:
            OrientedBBox containing center, rotation, and half-extents
        """
        center, rotation = self.get_axes()
        return OrientedBBox(
            center=center,
            axes=rotation,
            half_extent=(self.depth / 2, self.width / 2, self.height / 2),
        )

    def get_axes(self):
        """Return shelf space origin and axes using facing and world up."""
        pos, _ = self.get_world_pose()
        rotation = axes_to_rotation(forward=self.facing, up=np.array([0, 0, 1]))
        return pos, rotation

    def get_prim(self) -> SingleGeometryPrim:
        """Get the USD primitive of the shelf cell.

        Returns:
            USD primitive object (self)
        """
        return self

    def ensure_visible(self):
        """Ensure the shelf cell is visible."""
        set_prim_visibility(self.prim, visible=True)

    def ensure_invisible(self):
        """Ensure the shelf cell is invisible."""
        set_prim_visibility(self.prim, visible=False)

    def subdivide_width(
        self, positions_local: list[float], names: list[str] | None = None
    ) -> list["ShelfSpace"]:
        """Subdivide along LOCAL width (local +Y) using given positions in [0, self.width]."""
        if not positions_local:
            raise ValueError("positions_local must not be empty.")

        # sanitize: clamp to [0, width], add ends, sort unique
        b = [float(x) for x in positions_local]
        if any(x < 0.0 or x > self.width for x in b):
            raise ValueError(f"All positions must lie in [0, {self.width}].")
        b.extend([0.0, self.width])
        borders = tuple(sorted(set(b)))
        if len(borders) < 2:
            raise ValueError("Not enough distinct positions to form segments.")

        # idempotency: only one layout allowed for this parent
        if self._subdiv_positions_local is None:
            self._subdiv_positions_local = borders
        elif self._subdiv_positions_local != borders:
            raise RuntimeError(
                "This cell has already been subdivided with a different layout."
            )

        # create sub-cells for each consecutive segment
        base_pos, base_orn = self.prim.get_world_pose()
        base_pos = np.asarray(base_pos, dtype=float)
        base_rot = R.from_quat(base_orn, scalar_first=True)
        created: list[ShelfSpace] = []
        for i in range(len(borders) - 1):
            left, right = borders[i], borders[i + 1]
            seg_w = right - left
            if seg_w <= 1e-9:
                continue  # skip degenerate slices

            # local width axis midpoint offset relative to parent's center (along +Y)
            seg_mid = 0.5 * (left + right)
            dy = seg_mid - 0.5 * self.width

            # place child: shift along parent's width axis (local +Y)
            width_axis_w = base_rot.apply([0.0, 1.0, 0.0])
            pos = (base_pos + width_axis_w * dy).tolist()

            name = (
                names[i]
                if names and i < len(names)
                else f"sub_cell_{len(self.virtual_sub_cells)}"
            )
            sub = ShelfSpace(
                prim_path=f"{self.prim_path}/{name}",
                row_range=self.row_idx,
                col_range=self.col_idx,
                name=name,
                position=pos,
                orientation=base_orn,
                scale=[self.depth, seg_w, self.height],
                visible=False,
                has_ceiling=self.has_ceiling,
                visual_material=None,
                facing=self.facing,
            )
            sub.parent = self
            self.virtual_sub_cells.append(sub)
            created.append(sub)
        return created

    def subdivide_by_segments(
        self, segments: list[tuple[float, float]]
    ) -> list["ShelfSpace"]:
        """Subdivide along local width using `(left, right)` segments within `[0, width]`.

        World frame: FLU (x=Front, y=Left, z=Up).
        Assumptions:
        - Cell's local Z is aligned with world Z (yaw-only orientation).
        - `get_world_pose()` returns (position, orientation) where orientation is a quaternion in wxyz order.
        """
        if not segments:
            raise ValueError("segments must not be empty.")

        # Validate segment ranges are inside [0, width] and non-empty
        for left, right in segments:
            if left < 0.0 or right > self.width or right <= left:
                raise ValueError(
                    f"Invalid segment ({left}, {right}) for width {self.width}."
                )

        # Idempotency: only one layout allowed for this parent
        new_borders = tuple(sorted({x for seg in segments for x in seg}))
        if self._subdiv_positions_local is None:
            self._subdiv_positions_local = new_borders
        elif self._subdiv_positions_local != new_borders:
            raise RuntimeError(
                "This cell has already been subdivided with a different layout."
            )

        def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
            n = float(np.linalg.norm(v))
            return v / n if n > eps else v

        # Parent world pose (position xyz in meters, orientation wxyz)
        base_pos_w, base_quat_w = self.get_world_pose()
        base_pos_w = np.asarray(base_pos_w, dtype=float)
        base_quat_w = np.asarray(base_quat_w, dtype=float)

        # local->world rotation (SciPy expects xyzw)
        R_wl = R.from_quat(base_quat_w, scalar_first=True)

        # Local Y axis (width) in world coords; enforce yaw-only
        y_axis_w = R_wl.apply([0.0, 1.0, 0.0])
        y_axis_w = np.asarray(y_axis_w, dtype=float)
        y_axis_w[2] = 0.0  # drop any tilted
        y_axis_w = _normalize(y_axis_w)
        if not np.isfinite(y_axis_w).all() or np.linalg.norm(y_axis_w) < 1e-12:
            y_axis_w = np.array([0.0, 1.0, 0.0], dtype=float)  # fallback to +Y

        # Start edge of the cell along width axis (右边缘作为 0)
        start_edge_w = base_pos_w - 0.5 * self.width * y_axis_w

        created: list[ShelfSpace] = []
        for i, (left, right) in enumerate(segments):
            seg_w = float(right - left)
            if seg_w <= 1e-9:
                continue

            seg_mid = 0.5 * (float(left) + float(right))
            sub_center_w = (start_edge_w + seg_mid * y_axis_w).tolist()

            sub_quat_w = base_quat_w.tolist()

            name = f"{self.name}_sub_cell_{i}"
            prim_path = f"{self.prim_path.rsplit('/', 1)[0]}/{name}"

            sub = ShelfSpace(
                prim_path=prim_path,
                row_range=self.row_idx,
                col_range=self.col_idx,
                name=name,
                position=sub_center_w,  # world xyz
                orientation=sub_quat_w,  # wxyz
                scale=[  # x=depth, y=width, z=height
                    self.depth,
                    seg_w,
                    self.height,
                ],
                visible=False,
                has_ceiling=self.has_ceiling,
                visual_material=None,
                facing=self.facing,
                cell_type="virtual",
            )
            sub.parent = self
            self.virtual_sub_cells.append(sub)
            created.append(sub)

        return created
