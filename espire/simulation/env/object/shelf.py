"""Shelf objects and panel layout helpers."""

import collections.abc
import os

import numpy as np
from intervaltree import IntervalTree
from scipy.spatial.transform import Rotation as R
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.utils.geometry.spatial_transform import (
    OrientedBBox,
    axes_to_rotation,
)

try:
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.prims import SingleXFormPrim
    from isaacsim.core.utils.semantics import add_update_semantics
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


PANEL_THICKNESS = 0.018
DEFAULT_PHYSICS_MATERIAL = PhysicsMaterial(
    "/World/Physics_Materials/bookshelf", "bookshelf"
)


def build_panel_tree(panel_config):
    """Build interval trees from panel configuration.

    Args:
        panel_config: list of panel line configurations where each line
            contains start/end intervals for panel positions

    Returns:
        list of IntervalTree objects representing panel configurations
    """
    trees = []
    for line in panel_config:
        tree = IntervalTree()
        for start, end in line:
            tree[start:end] = True
        trees.append(tree)
    return trees


class Shelf:
    """Runtime container holding prim, obstacles, cell zooms & convenience APIs.

    This class represents a bookshelf object in the simulation, managing
    the physical primitive, obstacle panels, available cell zooms, and
    providing query interfaces for spatial relationships.
    """

    def __init__(
        self,
        *,
        prim: SingleXFormPrim,
        facing: np.ndarray,
        width: float,
        height: float,
        depth: float,
        obstacles: dict[str, FixedCuboid],
        cells: list[ShelfSpace],
        layout_index: np.ndarray,
        cell_map: dict[tuple[int, int], ShelfSpace],
        row_to_cells: dict[int, list[ShelfSpace]],
        col_to_cells: dict[int, list[ShelfSpace]],
        base_hegiht: float = 0,
    ):
        """Initialize a bookshelf object.

        Note:
            This constructor is not used directly - call BookshelfBuilder.build() instead.

        Args:
            prim: USD primitive representing the bookshelf
            facing: Direction vector the bookshelf is facing
            width: Width of the bookshelf in meters
            height: Height of the bookshelf in meters
            depth: Depth of the bookshelf in meters
            obstacles: Dictionary of obstacle panel primitives
            cells: list of available shelf cells
            layout_index: 2D array representing shelf layout
            cell_map: Mapping from (row, col) to ShelfCell objects
            row_to_cells: Mapping from row index to list of cells
            col_to_cells: Mapping from column index to list of cells
        """
        self.prim = prim
        self.facing = facing
        self._obstacles = obstacles
        self.cells = cells
        self._layout_index = layout_index
        self._cell_map = cell_map
        self._row_to_cells = row_to_cells
        self._col_to_cells = col_to_cells
        self.width = width
        self.height = height
        self.depth = depth
        self.num_rows = len(self._row_to_cells)
        self.num_cols = len(self._col_to_cells)
        self.base_height = base_hegiht

        self._adjacent_map: dict[ShelfSpace, set[ShelfSpace]] = {}
        self.make_adjacent_map()

        add_update_semantics(self.prim.prim, "bookshelf")



    def get_world_pose(self):
        """Return the bookshelf's world pose from its root prim."""
        return self.prim.get_world_pose()

    # -------------------  Public query helpers  ---------------------- #
    def get_cell(self, row: int, col: int) -> ShelfSpace | None:
        """Get the zoom space at a specific row and column.

        Args:
            row: Row index in the shelf
            col: Column index in the shelf

        Returns:
            ShelfCell object at the specified position, or None if no cell exists
        """
        return self._cell_map.get((row, col))

    def get_cells_in_row(self, row: int) -> list[ShelfSpace]:
        """Get all cells in a specific row.

        Args:
            row: Row index in the shelf

        Returns:
            list of ShelfCell objects in the specified row, empty list if row doesn't exist
        """
        return self._row_to_cells.get(row, [])

    def get_cells_in_col(self, col: int) -> list[ShelfSpace]:
        """Get all cells in a specific column.

        Args:
            col: Column index in the shelf

        Returns:
            list of ShelfCell objects in the specified column, empty list if column doesn't exist
        """
        return self._col_to_cells.get(col, [])

    def make_adjacent_map(self):
        """Precompute adjacent cells for all cells in the shelf.

        Builds a mapping from each cell to its neighboring cells in
        the four cardinal directions (up, down, left, right).
        """
        for z in self.cells:
            neighbors = set()
            for r in range(z.row_idx[0], z.row_idx[1] + 1):  # for r in z.row_idx:
                for c in range(z.col_idx[0], z.col_idx[1] + 1):  # for c in z.col_idx:
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        neighbor = self._cell_map.get((r + dr, c + dc))
                        if neighbor and neighbor != z:
                            neighbors.add(neighbor)
            self._adjacent_map[z] = list(neighbors)

    def get_adjacent(self, cell: ShelfSpace) -> list[ShelfSpace]:
        """Get precomputed adjacent cells for a given cell.

        Args:
            cell: ShelfCell object to find neighbors for

        Returns:
            list of adjacent ShelfCell objects, empty list if no neighbors found
        """
        return self._adjacent_map.get(cell, [])

    # -------------------  Physics export  ---------------- #

    def get_obstacles(self) -> dict[str, dict[str, collections.abc.Sequence[float]]]:
        """Get obstacle data for physics simulation.

        Returns:
            Dictionary mapping obstacle names to their physical properties,
            including dimensions (dims) and pose (position + orientation)
        """
        results = {}
        for key, obj in self._obstacles.items():
            dims = obj.get_local_scale().tolist()
            position, orientation = obj.get_world_pose()
            pose = [*position, *orientation]
            results[f"bookshelf_{key.split('/')[-1]}"] = {
                "dims": [float(i) for i in dims],
                "pose": [float(i) for i in pose],
            }
        return results

    def add_virtual_cell(self, row: int, col: int, box: OrientedBBox) -> None:
        """Add a virtual cell to the shelf layout.

        Args:
            row: Row index in the shelf
            col: Column index in the shelf
        """
        self._layout_index[row][col] = 0

    def get_obb(self) -> OrientedBBox:
        """Get the oriented bounding box.

        Returns:
            OrientedBBox containing center, rotation, and half-extents
        """
        center = self.prim.get_world_pose()[0]
        center[2] = self.height / 2
        return OrientedBBox(
            center=center,
            axes=self.get_axes(),
            half_extent=(self.depth / 2, self.width / 2, self.height / 2),
        )

    def get_axes(self) -> tuple[np.ndarray, R]:
        """Return shelf origin and orientation built from facing + world up."""
        pos, _ = self.prim.get_world_pose()
        rotation = axes_to_rotation(forward=self.facing, up=np.array([0, 0, 1]))
        return pos, rotation
