"""Shelf and bookshelf manipulation utilities for the ESR simulation framework.

This module provides utilities for:
- Bookshelf object creation and management
- Shelf cell and positioning operations
- Book placement and arrangement on shelves
- Interval-based shelf space management

All functions support efficient shelf operations for simulation scenarios.
"""

import collections.abc
import os
from collections import defaultdict
from typing import Literal

import numpy as np
from intervaltree import IntervalTree
from scipy.spatial.transform import Rotation as R

from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.book import Book
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.object.shelf import PANEL_THICKNESS, Shelf
from espire.simulation.utils.asset import AssetLoader
from espire.simulation.utils.geometry.spatial_transform import (
    rot_degrees_to_orientation,
)
from espire.utils.path import get_assets_path

try:
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.prims import SingleXFormPrim
    from isaacsim.core.utils.prims import create_prim, get_prim_at_path
    from pxr import UsdShade, Sdf
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


def _split_matrix_into_submatrices(matrix) -> list[tuple[int, int, int, int]]:
    """Split '1's in a binary matrix into submatrices.

    Args:
        matrix: 2D array_like - The input binary matrix

    Returns:
        list of tuple: list of submatrices, each represented by
        (min_row, min_col, max_row, max_col). Intervals are [min, max)
    """

    def expand(matrix, rows, cols, i, j):
        max_col = j + 1
        while max_col < cols and matrix[i][max_col] == 1:
            max_col += 1

        max_row = i + 1
        while max_row < rows and np.all(matrix[max_row][j:max_col] == 1):
            max_row += 1

        return (i, j, max_row, max_col)

    matrix_copy = matrix.copy()
    rows, cols = matrix_copy.shape
    submatrices = []

    for i in range(rows):
        for j in range(cols):
            if matrix_copy[i][j] == 1:
                # Find a new 1, start expanding the maximum rectangle
                min_r, min_c, max_r, max_c = expand(matrix_copy, rows, cols, i, j)
                matrix_copy[min_r:max_r, min_c:max_c] = 0
                submatrices.append((min_r, min_c, max_r, max_c))

    return submatrices


def _list_cells(matrix, has_bottom) -> list[tuple[int, int, int, int]]:
    """List ``0`` submatrices with ``1`` as the bottom boundary in a binary matrix.

    Args:
        matrix: 2D array_like - The input binary matrix
        has_bottom: bool - Whether to require bottom support

    Returns:
        list of tuple: list of submatrices, each represented by
        (min_row, min_col, max_row, max_col)
    """

    def expand(matrix, rows, cols, i, j):
        # Start expanding upward
        max_row = i + 1
        while max_row < rows and matrix[max_row][j] == 0:
            max_row += 1

        # Start expanding to the right
        max_col = j + 1
        while max_col < cols:
            # Ensure all new rows in this column are 0 and either in row 0 or above 1
            if np.all(matrix[i:max_row, max_col] == 0) and (
                max_row == rows or matrix[max_row][max_col] == 1
            ):
                max_col += 1
            else:
                break

        return (i, j, max_row, max_col)

    matrix_copy = matrix.copy()
    rows, cols = matrix_copy.shape
    submatrices = []

    for i in range(rows):
        for j in range(cols):
            if matrix_copy[i][j] == 0:
                # Find a new 0, start expanding the maximum rectangle
                min_r, min_c, max_r, max_c = expand(matrix_copy, rows, cols, i, j)
                # Mark this region as processed
                matrix_copy[min_r:max_r, min_c:max_c] = 1
                # Only add submatrices with bottom 1
                if has_bottom or max_r < rows:
                    submatrices.append((min_r, min_c, max_r, max_c))

    return submatrices


class ShelfBuilder:
    """Builder class for constructing shelf objects from configuration.

    This class provides a fluent interface for building shelf objects
    with customizable layouts, dimensions, and materials.
    """

    _DEFAULT_PHYSICS_MATERIAL = PhysicsMaterial(
        "/World/Physics_Materials/shelf", "shelf"
    )

    # -------------------  Entry helpers  ----------------------------- #

    @classmethod
    def from_config(cls, cfg: dict, *, position=None, rotation: float = 0) -> "Shelf":
        """Create a shelf from configuration dictionary.

        Args:
            cfg: Configuration dictionary for the bookshelf
            position: Position override (tuple[float, float, float] | None)
            rotation: Rotation angle in degrees

        Returns:
            Constructed Bookshelf object
        """
        builder = cls(cfg, position=position, rotation=rotation)
        return builder.build()

    # -------------------  Construction life‑cycle  ------------------- #

    def __init__(self, cfg: dict, *, position=None, rotation: float = 0):
        """Initialize the bookshelf builder.

        Args:
            cfg: Configuration dictionary containing bookshelf settings
            position: Position override for the bookshelf (tuple[float, float, float] | None)
            rotation: Rotation angle in degrees
        """
        self.cfg = cfg
        self.position = position
        self.rotation = rotation

        # Pre‑compute simple aliases
        self.rows = cfg["row"]
        self.columns = cfg["col"]
        self.layout = np.array(cfg["layout"], dtype=int)
        self.row_heights = np.array(cfg["row_heights"], dtype=float)
        self.column_widths = np.array(cfg["column_widths"], dtype=float)
        self.base_height = cfg["base_height"]
        self.depth = cfg["depth"]
        self.back_panel = cfg["back_panel"]
        self.has_bottom = cfg.get("has_bottom", False) or self.base_height > 0
        self.texture = cfg.get("texture")

        self.row_panels = self._build_interval_list(cfg["row_panels"], axis="row")
        self.col_panels = self._build_interval_list(cfg["column_panels"], axis="col")

        # runtime accumulators
        self._obstacles: dict[str, FixedCuboid] = {}
        self._cell_map: dict[tuple[int, int], ShelfSpace] = {}
        self._row_to_cells: dict[int, list[ShelfSpace]] = defaultdict(list)
        self._col_to_cells: dict[int, list[ShelfSpace]] = defaultdict(list)

        # Materials / textures
        self._visual_material = AssetLoader.get_texture_material("shelf", self.texture)
        self._physics_material = self._DEFAULT_PHYSICS_MATERIAL

    # ---------------------------------------------------------------- #
    #  PUBLIC BUILD METHOD                                             #
    # ---------------------------------------------------------------- #

    def build(self) -> Shelf:
        """Execute full construction pipeline and return the assembled Shelf.

        Returns:
            Fully constructed Shelf object
        """
        self._check_inputs()

        # Facing vector & root prim
        facing = self._facing_vector_from_rotation(self.rotation)
        self.width, self.height = self._calc_outer_dims()
        root_prim = self._create_root_prim()

        # Build blocks & panels
        self.shelf_heights, self.shelf_widths = self._calc_position_matrix()
        layout_with_panels = self._get_ext_layouts()

        self._build_basic_blocks(root_prim.prim_path)
        self._build_layout_blocks(root_prim.prim_path, layout_with_panels)
        cells = self._build_cells(root_prim.prim_path, layout_with_panels)

        if self.rotation:
            ori = rot_degrees_to_orientation([0, 0, self.rotation])
            root_prim.set_world_pose(orientation=ori)
        if self.position is not None:
            root_prim.set_world_pose(self.position)

        # Deduplicate row/col lists
        for r in self._row_to_cells:
            self._row_to_cells[r] = list(dict.fromkeys(self._row_to_cells[r]))
        for c in self._col_to_cells:
            self._col_to_cells[c] = list(dict.fromkeys(self._col_to_cells[c]))

        # Assemble lightweight shelf
        layout_index = np.full((self.rows, self.columns), None, dtype=object)
        for (r, c), z in self._cell_map.items():
            layout_index[r, c] = z.prim_path

        self._add_door(root_prim.prim_path)

        return Shelf(
            prim=root_prim,
            facing=facing,
            width=self.width,
            height=self.height,
            depth=self.depth,
            obstacles=self._obstacles,
            cells=cells,
            layout_index=layout_index,
            cell_map=self._cell_map,
            row_to_cells=self._row_to_cells,
            col_to_cells=self._col_to_cells,
            base_hegiht=self.base_height,
        )


    #HACK
    @staticmethod
    def _clone_world_mat_as_object(src_mat, dst_path):
        stage = get_current_env().world.stage
        src_prim = src_mat.GetPrim()

        def _copy_prim(src, dst_parent_path):
            dst_path = dst_parent_path.AppendChild(src.GetName())
            dst_prim = stage.DefinePrim(dst_path, src.GetTypeName())
            for attr in src.GetAttributes():
                new_attr = dst_prim.CreateAttribute(attr.GetName(), attr.GetTypeName())
                if attr.HasValue():
                    new_attr.Set(attr.Get())
            for rel in src.GetRelationships():
                new_rel = dst_prim.CreateRelationship(rel.GetName(), rel.GetTargetsRelType())
                new_rel.SetTargets(rel.GetTargets())
            for child in src.GetChildren():
                _copy_prim(child, dst_path)
            return dst_prim

        dst_prim = _copy_prim(src_prim, Sdf.Path(dst_path).GetParentPath())
        dst_mat = UsdShade.Material(dst_prim)

        surf = dst_mat.GetSurfaceOutput().GetConnectedSource()
        if surf:
            shader = UsdShade.Shader(surf[0].GetPrim())
            shader.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(False)

        return dst_mat

    def _add_door(self, root_path: str):
        dir_path = get_assets_path() / "subassembly" / "shelf_door"
        usd_path, config = UsdObject.load_config_from_directory(dir_path)
        door = UsdObject(
            name="door", prim_path=f"{root_path}/door", usd_path=usd_path, config=config
        )
        old_x = config["SubAssembly"]["Size"][
            "SizeX"
        ]  # along door local X (mapped to shelf Y)
        old_y = config["SubAssembly"]["Size"][
            "SizeY"
        ]  # thickness (we'll treat as shelf X)
        old_z = config["SubAssembly"]["Size"]["SizeZ"]

        new_x = old_x
        new_y = self.width - 0.02 * 2
        new_z = self.base_height - 0.02 * 2

        ratio = [new_x / old_x, new_y / old_y, new_z / old_z]
        door._delta_scale(ratio)

        door_thk = new_x  # assumed thickness along shelf X
        # place flush to inner front face (+X side)
        x = self.depth / 2 + door_thk / 2
        translation = np.array([x, 0.0, 0.02])
        door.prim.set_local_pose(translation=translation)

        vm_prim = get_prim_at_path(self._visual_material.prim_path)
        material = UsdShade.Material(vm_prim)

        for mp_path in config["Colorable"]:
            full_path = f"{door.prim_path}/{mp_path}"
            prim = get_prim_at_path(full_path)
            binding_api = UsdShade.MaterialBindingAPI(prim)
            binding_api.UnbindDirectBinding()
            binding_api.Bind(material, UsdShade.Tokens.weakerThanDescendants)

    # =================================================================
    #  Internal helpers (mostly cut‑&‑pasted from original class)      #
    # =================================================================

    # ----------  validation & trivial utils  ------------------------- #

    def _check_inputs(self) -> None:
        """Validate input configuration parameters.

        Raises:
            AssertionError: If any configuration parameter is invalid
        """
        assert self.rotation in {0, 90, -90, 180, -180}
        assert len(self.row_heights) == self.rows
        assert len(self.column_widths) == self.columns
        assert self.layout.shape == (self.rows, self.columns)
        assert len(self.row_panels) == self.rows
        assert len(self.col_panels) == self.columns + 1

    @staticmethod
    def _build_interval_list(
        source: collections.abc.Sequence[collections.abc.Sequence[tuple[int, int]]],
        *,
        axis: str,
    ) -> list[IntervalTree]:
        """Build interval trees from panel configuration.

        Args:
            source: Sequence of panel intervals
            axis: Which axis this represents ('row' or 'col')

        Returns:
            list of IntervalTree objects representing panel intervals
        """
        result = []
        for line in source:
            tree = IntervalTree()
            for start, end in line:
                tree[start:end] = True
            result.append(tree)
        return result

    @staticmethod
    def _facing_vector_from_rotation(rotation: float) -> np.ndarray:
        """Return facing +X rotated around +Z by ``rotation`` degrees."""
        rad = np.deg2rad(rotation)
        c, s = np.cos(rad), np.sin(rad)
        return np.array([c, s, 0.0])  # Rz(rotation) * [1,0,0]

    # ----------  geometry calculations  ----------------------------- #

    def _calc_outer_dims(self) -> tuple[float, float]:
        """Calculate outer dimensions of the bookshelf.

        Returns:
            A tuple containing (width, height) of the bookshelf
        """
        width = np.sum(self.column_widths) + (self.columns + 1) * PANEL_THICKNESS
        height = (
            np.sum(self.row_heights) + self.rows * PANEL_THICKNESS + self.base_height
        )

        return width, height

    def _create_root_prim(self) -> SingleXFormPrim:
        """Create the root primitive for the bookshelf."""
        path = "/World/Objects/bookshelf"
        # Build everything in local space with origin at front-left-bottom (0,0,0).
        create_prim(prim_path=path)
        return SingleXFormPrim(prim_path=path, name="bookshelf")

    def _calc_position_matrix(self) -> tuple[list[float], list[float]]:
        """Z edges (heights) and Y edges (widths) measured from 0..height/width."""
        current_height = self.base_height
        shelf_heights = [self.base_height]
        for i in reversed(range(self.rows)):
            block_h = self.row_heights[i]
            shelf_heights.append(current_height + block_h)
            current_height += block_h + PANEL_THICKNESS
            shelf_heights.append(current_height)
        shelf_heights.reverse()

        width_start = PANEL_THICKNESS
        shelf_widths = [0, PANEL_THICKNESS]
        for j in range(self.columns):
            block_w = self.column_widths[j]
            shelf_widths.append(width_start + block_w)
            width_start += block_w + PANEL_THICKNESS
            shelf_widths.append(width_start)
        return shelf_heights, shelf_widths

    # ----------  construction blocks  ------------------------------- #

    def _build_basic_blocks(self, root_path: str) -> None:
        """Build base and back panel with origin at bottom center (0,0,0)."""
        if self.base_height > 0:
            base = FixedCuboid(
                prim_path=f"{root_path}/base",
                name="bookshelf/base",
                size=1.0,
                scale=np.array([self.depth, self.width, self.base_height]),  # X,Y,Z
                position=np.array([0.0, 0.0, self.base_height / 2]),
                visual_material=self._visual_material,
                physics_material=self._physics_material,
            )
            self._obstacles[base.prim_path] = base

        if self.back_panel:
            panel = FixedCuboid(
                prim_path=f"{root_path}/back_panel",
                name="bookshelf/back_panel",
                size=1.0,
                scale=np.array([PANEL_THICKNESS, self.width, self.height]),
                position=np.array(
                    [-self.depth / 2 + PANEL_THICKNESS / 2, 0.0, self.height / 2]
                ),
                visual_material=self._visual_material,
                physics_material=self._physics_material,
            )
            self._obstacles[panel.prim_path] = panel

    def _get_ext_layouts(self) -> np.ndarray:
        """Get extended layout matrix including panels.

        Returns:
            Extended layout matrix with panel information
        """
        rows_ext = len(self.shelf_heights) - 1
        cols_ext = len(self.shelf_widths) - 1
        ext = np.zeros((rows_ext, cols_ext))

        # original mapping logic (copy‑paste)
        for i in range(self.rows):
            for j in range(self.columns):
                r, c = 2 * i + 1, 2 * j + 1
                ext[r, c] = self.layout[i, j]
        for i, tree in enumerate(self.row_panels):
            for it in tree:
                ext[2 * i, 2 * it.begin : 2 * it.end + 1] = 1
        for j, tree in enumerate(self.col_panels):
            for it in tree:
                max_row = min(2 * it.end + 1, rows_ext)
                ext[2 * it.begin : max_row, 2 * j] = 1
        return ext

    def _build_layout_blocks(self, root_path: str, ext_layout: np.ndarray) -> None:
        """Blocks fill full depth (X), span in Y/Z, centered at X=0; Y is centered by subtracting width/2."""
        half_w = self.width / 2.0
        for min_r, min_c, max_r, max_c in _split_matrix_into_submatrices(ext_layout):
            name = f"block_{min_r}_{min_c}_{max_r}_{max_c}"
            path = f"{root_path}/{name}"

            size_y = abs(self.shelf_widths[max_c] - self.shelf_widths[min_c])
            size_z = abs(self.shelf_heights[max_r] - self.shelf_heights[min_r])
            pos_y = (self.shelf_widths[min_c] + self.shelf_widths[max_c]) / 2 - half_w
            pos_z = (self.shelf_heights[min_r] + self.shelf_heights[max_r]) / 2

            cuboid = FixedCuboid(
                prim_path=path,
                name=name,
                size=1.0,
                scale=np.array([self.depth, size_y, size_z]),
                position=np.array([0.0, pos_y, pos_z]),
                visual_material=self._visual_material,
                physics_material=self._physics_material,
            )
            self._obstacles[cuboid.prim_path] = cuboid

    def _build_cells(self, root_path: str, ext_layout: np.ndarray) -> list[ShelfSpace]:
        """Empty cells occupy usable depth (X), Y/Z from layout, origin at bottom center."""
        half_w = self.width / 2.0
        depth_reduction = PANEL_THICKNESS if self.back_panel else 0.0
        depth_pad = 0.005 if self.back_panel else 0.0  # small tolerance towards back panel
        usable_depth = max(self.depth - depth_reduction + depth_pad, 0.0)
        x_shift = 0.5 * (depth_reduction - depth_pad)
        cells = []
        for idx, border in enumerate(_list_cells(ext_layout, self.has_bottom)):
            min_r, min_c, max_r, max_c = border

            size_y = abs(self.shelf_widths[max_c] - self.shelf_widths[min_c])
            size_z = abs(self.shelf_heights[max_r] - self.shelf_heights[min_r])
            if size_y <= PANEL_THICKNESS or size_z <= PANEL_THICKNESS:
                continue

            pos_y = (self.shelf_widths[min_c] + self.shelf_widths[max_c]) / 2 - half_w
            pos_z = (self.shelf_heights[min_r] + self.shelf_heights[max_r]) / 2

            o_min_r, o_min_c = (min_r - 1) // 2, (min_c - 1) // 2
            o_max_r, o_max_c = (max_r - 1) // 2, (max_c - 1) // 2
            # Clamp to valid index range so we never emit -1 for top/left open layouts.
            o_min_r = max(0, min(self.rows - 1, o_min_r))
            o_max_r = max(0, min(self.rows - 1, o_max_r))
            o_min_c = max(0, min(self.columns - 1, o_min_c))
            o_max_c = max(0, min(self.columns - 1, o_max_c))
            if o_min_r > o_max_r or o_min_c > o_max_c:
                continue
            cell_type = "panel" if (o_max_c - o_min_c + 1 == self.columns) else "cell"
            cell = ShelfSpace(
                prim_path=f"{root_path}/cell_{idx}",
                name=f"cell_{idx}",
                row_range=(o_min_r, o_max_r),
                col_range=(o_min_c, o_max_c),
                size=1.0,
                scale=[usable_depth, size_y, size_z],
                position=[x_shift, pos_y, pos_z],
                has_ceiling=min_r > 0,
                visible=False,
                facing=self._facing_vector_from_rotation(self.rotation),
                cell_type=cell_type,
            )
            cells.append(cell)

            for r in range(o_min_r, o_max_r + 1):
                for c in range(o_min_c, o_max_c + 1):
                    self._cell_map[(r, c)] = cell
                    self._row_to_cells[r].append(cell)
                    self._col_to_cells[c].append(cell)
        return cells


class PanelSplitter:
    """Split shelf panels into usable segments with multiple strategies.

    Each strategy computes free regions along the cell width axis.
    """

    EPS: float = 1e-9
    MIN_SEG: float = 0.05

    # ----------------------------- Core helpers -----------------------------

    @classmethod
    def _get_occupied_intervals(
        cls, cell: ShelfSpace, items: list[UsdObject]
    ) -> list[tuple[float, float]]:
        """
        Project items onto the cell's LOCAL width axis (local Y), return clamped intervals in [0, cell.width].

        Assumptions:
        - World frame is FLU: x=Front, y=Left, z=Up.
        - Cell's local Z is aligned with world Z (yaw-only orientation).
        - All input quaternions are in wxyz order.
        """
        cell_center_w, cell_quat_w = cell.get_world_pose()
        # local -> world rotation (SciPy expects xyzw)
        R_wl = R.from_quat(cell_quat_w, scalar_first=True)

        # Local Y (width) axis in world coords; enforce Z-alignment (yaw-only)
        y_axis_w = R_wl.apply([0.0, 1.0, 0.0])
        y_axis_w = np.asarray(y_axis_w, dtype=float)
        y_axis_w[2] = 0.0
        ny = np.linalg.norm(y_axis_w)
        y_axis_w = (
            y_axis_w / ny if ny > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=float)
        )

        # Left edge of the cell along width axis
        cell_center_w = np.asarray(cell_center_w, dtype=float)
        start_edge_w = cell_center_w - 0.5 * cell.width * y_axis_w

        intervals: list[tuple[float, float]] = []
        for item in items:
            obb = item.get_obb()
            center_w = np.asarray(obb.center, dtype=float)
            half_extents = np.asarray(obb.half_extent, dtype=float)

            # OBB axes in world (3 unit vectors). Accept SciPy Rotation.
            axes_w = obb.axes.apply(np.eye(3))

            # Projection radius of OBB onto width axis
            proj_coeffs = axes_w @ y_axis_w  # dot(a_i, x_axis_w)
            radius = float(np.sum(np.abs(proj_coeffs) * half_extents))

            # Scalar projection of center from left edge along width axis
            t = float(np.dot(center_w - start_edge_w, y_axis_w))
            start, end = t - radius, t + radius

            # Clamp to [0, width]
            start_c = max(0.0, min(cell.width, start))
            end_c = max(0.0, min(cell.width, end))
            if end_c > start_c:
                intervals.append((start_c, end_c))

        return intervals

    @classmethod
    def _all_segments_in_domain(
        cls,
        width: float,
        occupied: list[tuple[float, float]],
        query_interval: tuple[float, float],
    ) -> list[tuple[float, float, bool]]:
        """
        Partition [q_start, q_end] into contiguous free/occupied segments.

        Returns a list of (start, end, is_occupied) matching
        _free_segments_in_domain formatting.

        Notes:
        - Segments are clipped to [0, width] and then to [q_start, q_end].
        - Consecutive segments alternate between free and occupied; the first one is free
            iff q_start lies outside any occupied interval.
        - Segments shorter than MIN_SEG are dropped.
        """
        q_start = max(0.0, float(query_interval[0]))
        q_end = min(float(width), float(query_interval[1]))
        if q_end - q_start < cls.MIN_SEG:
            return []

        # No occupied → whole query is a single free segment
        if not occupied:
            return [(q_start, q_end, False)]

        # 1) Merge occupied intervals with EPS tolerance
        merged: list[list[float]] = []
        for s, e in sorted((float(s), float(e)) for s, e in occupied):
            if e <= s:
                continue
            if not merged or s > merged[-1][1] + cls.EPS:
                merged.append([s, e])
            else:
                merged[-1][1] = max(merged[-1][1], e)

        # 2) Intersect merged occupied with query
        occ_in_query: list[tuple[float, float]] = []
        for s, e in merged:
            a = max(q_start, s)
            b = min(q_end, e)
            if b - a >= cls.EPS:
                occ_in_query.append((a, b))

        # 3) Build the full partition: free gaps and occupied segments interleaved
        segments: list[tuple[float, float, bool]] = []
        cursor = q_start

        for s, e in occ_in_query:
            # free gap before this occupied segment
            gap_s = cursor
            gap_e = min(s, q_end)
            if gap_e - gap_s >= cls.MIN_SEG:
                segments.append((gap_s, gap_e, False))
            # then the occupied segment itself
            segments.append((s, e, True))
            cursor = max(cursor, e)
            if cursor >= q_end - cls.MIN_SEG:
                break

        # tail free gap
        if q_end - cursor >= cls.MIN_SEG:
            segments.append((cursor, q_end, False))

        # Remove any degenerate free leftovers (just in case)
        segments = [
            (a, b, o) for (a, b, o) in segments if (o) or (b - a >= cls.MIN_SEG)
        ]

        return segments

    @classmethod
    def _absorb_small_segments(
        cls, segments: list[tuple[float, float, bool]]
    ) -> list[tuple[float, float, bool]]:
        """Merge small free segments into neighbors until they clear the threshold.

        Occupied segments are never absorbed.
        """
        if not segments:
            return []

        segs = [list(s) for s in sorted(segments, key=lambda s: s[0])]
        changed = True
        while changed:
            changed = False
            if len(segs) <= 1:
                break

            i = 0
            while i < len(segs):
                left, right, is_occ = segs[i]
                w = right - left
                if is_occ or w >= cls.MIN_SEG - cls.EPS:
                    i += 1
                    continue

                left_ok = i > 0 and not segs[i - 1][2]
                right_ok = i < len(segs) - 1 and not segs[i + 1][2]

                if left_ok:
                    segs[i - 1][1] = segs[i][1]
                    segs.pop(i)
                elif right_ok:
                    segs[i + 1][0] = segs[i][0]
                    segs.pop(i)
                else:
                    i += 1
                changed = True

        return [tuple(s) for s in segs if s[1] - s[0] > cls.EPS]

    # ----------------------------- Split strategies -----------------------------

    @classmethod
    def object_split(cls, cell, objs: list, **kwargs) -> list[tuple[float, float]]:
        """Remove occupied space and return free intervals across the cell width.

        This is strategy 1.
        """
        W = float(cell.width)
        if not objs:
            return [(0.0, W)]

        book_blocks = cls._get_occupied_intervals(cell, objs)
        segments = cls._all_segments_in_domain(W, book_blocks, (0.0, W))
        merged = cls._absorb_small_segments(segments)

        final_segments = [
            (left, right) for (left, right, is_occ) in merged
        ]
        return final_segments

    @staticmethod
    def get_split_y(shelf: Shelf, axes_origin: np.ndarray, axes_rotation: R):
        """Return shelf-frame y where a +Y ray hits the front plane at x=depth/2."""
        shelf_axes_origin, shelf_axes_rotation = shelf.get_axes()
        depth = shelf.depth

        # Shelf front plane in world coordinates
        plane_normal = shelf_axes_rotation.as_matrix()[:, 0]
        plane_point = shelf_axes_origin + plane_normal * (depth / 2)

        # Ray definition in world coordinates
        ray_origin = axes_origin
        ray_dir = axes_rotation.as_matrix()[:, 0]

        denom = np.dot(ray_dir, plane_normal)
        if abs(denom) < 1e-6:
            raise ValueError("Ray is parallel to shelf front plane")

        t = np.dot(plane_point - ray_origin, plane_normal) / denom
        hit_world = ray_origin + t * ray_dir

        # Transform hit point into shelf frame
        hit_local = shelf_axes_rotation.inv().apply(hit_world - shelf_axes_origin)
        return hit_local[1]

    @classmethod
    def side_split(
        cls, cell, objs: list, split_at: float | None = None, **kwargs
    ) -> list[tuple[float, float]]:
        """Split the cell at a user-defined width position.

        This is strategy 2.
        """
        W = float(cell.width)
        book_blocks = cls._get_occupied_intervals(cell, objs)

        # user-specified split position (default = middle)
        if split_at is None:
            split_at = 0.5 * W

        if split_at <= 0.0:
            left_half, right_half = None, (0.0, W)
        elif split_at >= W:
            left_half, right_half = (0.0, W), None
        else:
            left_half, right_half = (0.0, split_at), (split_at, W)

        book_blocks = cls._get_occupied_intervals(cell, objs)
        segments = []
        if left_half is not None:
            segments.extend(cls._all_segments_in_domain(W, book_blocks, left_half))
        if right_half is not None:
            segments.extend(cls._all_segments_in_domain(W, book_blocks, right_half))
        merged = cls._absorb_small_segments(segments)

        final_segments = [
            (left, right) for (left, right, is_occ) in merged
        ]
        return final_segments

    @classmethod
    def cell_split(
        cls, cell: ShelfSpace, books: list[Book], shelf: Shelf
    ) -> list[tuple[float, float]]:
        """Align splits with neighboring cell boundaries when possible.

        This is strategy 3 and falls back to ``object_split`` when needed.
        """
        W = float(cell.width)

        # Step 1: find candidate neighbor row
        row_min, row_max = cell.row_idx
        neighbors = []

        # Try above
        if row_min > 0:
            above_cells = [
                shelf.get_cell(row_min - 1, c) for c in range(shelf.num_cols)
            ]
            if all(c.cell_type == "cell" for c in above_cells):
                neighbors.extend(above_cells)

        # Try below
        if not neighbors and row_max < shelf.num_rows - 1:
            below_cells = [
                shelf.get_cell(row_max + 1, c) for c in range(shelf.num_cols)
            ]
            if all(c.cell_type == "cell" for c in below_cells):
                neighbors.extend(below_cells)

        if not neighbors:
            # Fallback
            return cls.object_split(cell, books)

        # Step 2: collect intervals
        book_blocks = cls._get_occupied_intervals(cell, books)
        neighbor_intervals = cls._get_occupied_intervals(cell, neighbors)

        borders = {0.0, W}
        for left, right in neighbor_intervals:
            borders.add(max(0.0, min(W, left)))
            borders.add(max(0.0, min(W, right)))

        sorted_borders = sorted(borders)
        initial_segments = [
            (a, b)
            for a, b in zip(sorted_borders[:-1], sorted_borders[1:])
            if b - a > cls.EPS
        ]

        # Step 3: subtract books from each aligned region
        segments = []
        for start, end in initial_segments:
            segments.extend(
                cls._all_segments_in_domain(W, book_blocks, (start, end))
            )        
        merged = cls._absorb_small_segments(segments)

        final_segments = [
            (left, right) for (left, right, is_occ) in merged
        ]
        return final_segments

    @classmethod
    def proximity_split(
        cls, panel: ShelfSpace, target_cell: ShelfSpace, distance: float
    ) -> list[tuple[float, float]]:
        """Re-split a panel based on distance to one virtual cell.

        This is strategy 4 and only further divides existing boundaries.
        """
        if distance < 0:
            raise ValueError("distance must be non-negative")
        if target_cell.parent is not panel:
            raise ValueError("target_cell must belong to the given panel")

        W = float(panel.width)
        if W <= cls.EPS:
            return [(0.0, W)]

        # panel width axis and start edge in world frame (match subdivide_by_segments)
        panel_center_w, panel_quat_w = panel.get_world_pose()
        panel_center_w = np.asarray(panel_center_w, dtype=float)
        panel_quat_w = np.asarray(panel_quat_w, dtype=float)
        R_wl = R.from_quat(panel_quat_w, scalar_first=True)
        y_axis_w = R_wl.apply([0.0, 1.0, 0.0])
        y_axis_w[2] = 0.0
        norm = np.linalg.norm(y_axis_w)
        y_axis_w = y_axis_w / norm if norm > cls.EPS else np.array([0.0, 1.0, 0.0])
        start_edge_w = panel_center_w - 0.5 * W * y_axis_w

        def _interval(cell: ShelfSpace) -> tuple[float, float]:
            center_w, _ = cell.get_world_pose()
            center_w = np.asarray(center_w, dtype=float)
            t = float(np.dot(center_w - start_edge_w, y_axis_w))
            half_w = float(cell.width) / 2.0
            left = max(0.0, min(W, t - half_w))
            right = max(0.0, min(W, t + half_w))
            return left, right

        existing_cells = panel.virtual_sub_cells if panel.virtual_sub_cells else [panel]
        boundaries = {0.0, W}
        for c in existing_cells:
            left, right = _interval(c)
            boundaries.update((left, right))

        tgt_l, tgt_r = _interval(target_cell)
        boundaries.update((tgt_l, tgt_r))

        if distance > 0.0:
            boundaries.add(max(0.0, tgt_l - distance))
            boundaries.add(min(W, tgt_r + distance))

        sorted_b = sorted(boundaries)
        segments = [(a, b) for a, b in zip(sorted_b[:-1], sorted_b[1:]) if b - a > cls.EPS]

        return segments


def determine_shelf_type(shelf: Shelf) -> Literal["panel", "cell", "mixed"]:
    """Classify a shelf layout as panel-only, cell-only, or mixed."""
    has_panel = False
    has_cell = False
    for r in range(shelf.num_rows):
        for c in range(shelf.num_cols):
            cell = shelf.get_cell(r, c)
            if cell.cell_type == "panel":
                has_panel = True
            if cell.cell_type == "cell":
                has_cell = True
            if has_panel and has_cell:
                break
        if has_panel and has_cell:
            break

    if has_panel and not has_cell:
        return "panel"
    elif has_cell and not has_panel:
        return "cell"
    else:
        return "mixed"
