"""Book object definitions and face semantics."""

from __future__ import annotations

import os
from enum import Enum
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.simulation.env.core.object import (
    GroundableBox,
    SingleRigidObject,
)
from espire.simulation.utils.geometry.spatial_transform import OrientedBBox

try:
    from isaacsim.core.prims import SingleXFormPrim
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


class BookFace(Enum):
    """Enumeration of book face identifiers.

    This enum defines the different faces/surfaces of a book object
    for spatial reasoning and manipulation tasks.
    """

    FRONT_COVER = "front_cover"
    BACK_COVER = "back_cover"
    TOP_EDGE = "top_edge"
    BOTTOM_EDGE = "bottom_edge"
    SPINE = "spine"
    FORE_EDGE = "fore_edge"

    @classmethod
    def get_opposite_mapping(cls) -> dict[BookFace, BookFace]:
        """Get mapping of each face to its opposite face.

        Returns:
            Dictionary mapping each BookFace to its opposite face
        """
        return {
            cls.FRONT_COVER: cls.BACK_COVER,
            cls.BACK_COVER: cls.FRONT_COVER,
            cls.TOP_EDGE: cls.BOTTOM_EDGE,
            cls.BOTTOM_EDGE: cls.TOP_EDGE,
            cls.SPINE: cls.FORE_EDGE,
            cls.FORE_EDGE: cls.SPINE,
        }

    @classmethod
    def get_lr_sides(cls) -> dict[BookFace, tuple[BookFace, BookFace]]:
        """Get mapping of faces to their left-right adjacent faces.

        Returns:
            Dictionary mapping each BookFace to its left and right adjacent faces
        """
        return {
            cls.FRONT_COVER: (cls.SPINE, cls.FORE_EDGE),
            cls.BACK_COVER: (cls.SPINE, cls.FORE_EDGE),
            cls.TOP_EDGE: (cls.SPINE, cls.FORE_EDGE),
            cls.BOTTOM_EDGE: (cls.SPINE, cls.FORE_EDGE),
            cls.SPINE: (cls.FRONT_COVER, cls.BACK_COVER),
            cls.FORE_EDGE: (cls.FRONT_COVER, cls.BACK_COVER),
        }

    @classmethod
    def get_tb_sides(cls) -> dict[BookFace, tuple[BookFace, BookFace]]:
        """Get mapping of faces to their top-bottom adjacent faces.

        Returns:
            Dictionary mapping each BookFace to its top and bottom adjacent faces
        """
        return {
            cls.FRONT_COVER: (cls.TOP_EDGE, cls.BOTTOM_EDGE),
            cls.BACK_COVER: (cls.TOP_EDGE, cls.BOTTOM_EDGE),
            cls.TOP_EDGE: (cls.FRONT_COVER, cls.BACK_COVER),
            cls.BOTTOM_EDGE: (cls.FRONT_COVER, cls.BACK_COVER),
            cls.SPINE: (cls.TOP_EDGE, cls.BOTTOM_EDGE),
            cls.FORE_EDGE: (cls.TOP_EDGE, cls.BOTTOM_EDGE),
        }

    @property
    def opposite(self) -> BookFace:
        """Get the opposite face of this face.

        Returns:
            The BookFace opposite to this face
        """
        return BookFace.get_opposite_mapping()[self]


class Book(SingleRigidObject, GroundableBox):
    """A book object with spatial reasoning capabilities.

    This class represents a book in the simulation with detailed face information
    and spatial relationships for manipulation tasks.
    """

    _DEFAULT_OBSTACLE_SHRINK = 0.0
    _OBSTACLE_SHRINK_THICKNESS = 0.004

    __slots__ = (
        "width",
        "height",
        "thickness",
        "_face_normals",
        "spine_on_positive_side",
    )

    # --- Class-level constant pools for normals and vertex indices ---
    _NORMALS_POS = {
        BookFace.FRONT_COVER: np.array([0.0, 0.0, 1.0]),
        BookFace.BACK_COVER: np.array([0.0, 0.0, -1.0]),
        BookFace.TOP_EDGE: np.array([1.0, 0.0, 0.0]),
        BookFace.BOTTOM_EDGE: np.array([-1.0, 0.0, 0.0]),
        BookFace.SPINE: np.array([0.0, 1.0, 0.0]),
        BookFace.FORE_EDGE: np.array([0.0, -1.0, 0.0]),
    }

    _NORMALS_NEG = {
        BookFace.FRONT_COVER: np.array([0.0, 0.0, 1.0]),
        BookFace.BACK_COVER: np.array([0.0, 0.0, -1.0]),
        BookFace.TOP_EDGE: np.array([1.0, 0.0, 0.0]),
        BookFace.BOTTOM_EDGE: np.array([-1.0, 0.0, 0.0]),
        BookFace.SPINE: np.array([0.0, -1.0, 0.0]),
        BookFace.FORE_EDGE: np.array([0.0, 1.0, 0.0]),
    }
    _DENSITY = 800.0

    def __init__(
        self, name: str, prim_path: str, usd_path: str, config: dict[str, Any]
    ):
        """Initialize a book object.

        Args:
            name: Name identifier for the book
            prim_path: USD primitive path where the book will be placed
            usd_path: Path to the USD file containing the book model
            config: Configuration dictionary containing book settings
        """
        book_cfg = config["Book"]
        self.width = book_cfg["Size"]["Width"]
        self.height = book_cfg["Size"]["Height"]
        self.thickness = book_cfg["Size"]["Thickness"]
        self._main_colors = config["Color"]
        super().__init__(name, prim_path, usd_path, config)
        obstacle_shrink = self._DEFAULT_OBSTACLE_SHRINK
        self.set_obstacle_shrink(obstacle_shrink)

        self.spine_on_positive_side = book_cfg["SpineOnPositiveSide"]
        self._face_normals = (
            Book._NORMALS_POS if self.spine_on_positive_side else Book._NORMALS_NEG
        )

        # Precompute per-face local corner offsets (4 corners each)
        half_dims = np.array([self.height, self.width, self.thickness]) / 2
        self._face_local_offsets = {}
        for face, norm in self._face_normals.items():
            # determine axis index and direction
            axis = int(np.argmax(np.abs(norm)))
            sign = int(np.sign(norm[axis]))
            # center offset on face
            center = np.zeros(3)
            center[axis] = sign * half_dims[axis]
            # in-plane axes
            in_axes = [i for i in range(3) if i != axis]
            # generate four corners
            verts = []
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    v = center.copy()
                    v[in_axes[0]] += s1 * half_dims[in_axes[0]]
                    v[in_axes[1]] += s2 * half_dims[in_axes[1]]
                    verts.append(v)
            self._face_local_offsets[face] = verts

    def __repr__(self) -> str:
        """Return string representation of the object.

        Returns:
            String representation showing object name
        """
        return f"Book({self.get_name()})"

    def get_colors(self) -> list[str]:
        """Get the names of the main colors of the book.

        Returns:
            Color configuration for the book
        """
        return self._main_colors

    def get_prim(self) -> SingleXFormPrim:
        """Get the USD primitive associated with this book.

        Returns:
            The USD primitive for this book
        """
        return self.prim

    def as_obstacle(self) -> tuple[str, dict[str, Any]]:
        """Convert book to obstacle with thickness-only shrink."""
        centroid, rotation, half_extent = self.get_obb()
        quat = rotation.as_quat(scalar_first=True)
        half_extent = np.array(half_extent)
        half_extent = np.maximum(
            half_extent - np.array([0.0, 0.0, self._OBSTACLE_SHRINK_THICKNESS]),
            0.0,
        )
        data = {
            "dims": (half_extent * 2 + 2e-3).tolist(),
            "pose": [*centroid.tolist(), *quat.tolist()],
        }
        return "cuboid", data

    def get_obb(self) -> OrientedBBox:
        """Get the oriented bounding box of the book.

        Returns:
            OrientedBBox containing center, rotation, and half-extents
        """
        return OrientedBBox(
            center=self.prim.get_world_pose()[0],
            axes=R.from_quat(self.prim.get_world_pose()[1], scalar_first=True),
            half_extent=(self.height / 2, self.width / 2, self.thickness / 2),
        )

    def get_name(self) -> str:
        """Get the name of the book.

        Returns:
            Book name as string
        """
        return self.name

    def get_face_normal(self, face: BookFace) -> np.ndarray:
        """Get the normal vector for a specific face.

        Args:
            face: The BookFace to get normal for

        Returns:
            3D normal vector for the specified face
        """
        return self._face_normals[face]

    def get_face_vertices(self, face: BookFace) -> list[np.ndarray]:
        """Get world-space corner vertices for a specific face.

        Args:
            face: The BookFace to get vertices for

        Returns:
            list of 4 corner vertices in world coordinates
        """
        position, orientation = self.prim.get_world_pose()
        rotation = R.from_quat(orientation, scalar_first=True)
        # apply rotation+translation to each precomputed local corner
        return [position + rotation.apply(v) for v in self._face_local_offsets[face]]

    def cover_size(self) -> tuple[float, float]:
        """Get the dimensions of the book cover.

        Returns:
            A tuple containing (width, height) of the cover
        """
        return self.width, self.height

    def top_size(self) -> tuple[float, float]:
        """Get the dimensions of the book top edge.

        Returns:
            A tuple containing (width, thickness) of the top edge
        """
        return self.width, self.thickness

    def spine_size(self) -> tuple[float, float]:
        """Get the dimensions of the book spine.

        Returns:
            A tuple containing (thickness, height) of the spine
        """
        return self.thickness, self.height

    def scale_to(self, x: float, y: float, z: float) -> None:
        """Scale the book to specified dimensions.

        Args:
            x: New height dimension
            y: New width dimension
            z: New thickness dimension

        Raises:
            RuntimeError: If attempting to scale after initialization
        """
        if self._initialized:
            raise RuntimeError("Do not scale after initialized")
        x_ratio = (x - 5e-4) / self.height
        y_ratio = (y - 5e-4) / self.width
        z_ratio = (z - 5e-4) / self.thickness
        self._delta_scale([x_ratio, y_ratio, z_ratio])
        pos, _ = self.prim.get_world_pose()
        pos[2] += (z - self.thickness) / 2
        self.prim.set_world_pose(position=pos)
        self.height, self.width, self.thickness = x, y, z

    def get_forward(self) -> np.ndarray | None:
        """Return the world-space forward vector (book spine direction)."""
        ori = self.prim.get_world_pose()[1]
        return R.from_quat(ori, scalar_first=True).apply(
            self.get_face_normal(BookFace.FRONT_COVER)
        )
    
    def get_up(self) -> np.ndarray:
        """Return the world-space up vector for the book."""
        ori = self.prim.get_world_pose()[1]
        return R.from_quat(ori, scalar_first=True).apply(
            self.get_face_normal(BookFace.TOP_EDGE)
        )
