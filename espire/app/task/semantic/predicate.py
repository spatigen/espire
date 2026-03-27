"""Semantic predicate classes used by parsed task goals."""

from typing import Any

import numpy as np
from espire.app.task.semantic.parsing import sym_predicate
from espire.app.task.semantic.constraints import (
    canonicalize_place_pose_constraint,
    match_place_pose_constraint,
)
from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.book import get_current_face_normal
from espire.simulation.utils.geometry.spatial_transform import point_to_obb
from espire.utils.logger import get_logger

LOGGER = get_logger(__name__)


@sym_predicate()
class Grasped:
    """Predicate that checks if a specified book is currently grasped."""

    def __init__(self, books: list, *, env: StudyRoomEnv | None = None):
        """
        Initialize Grasped predicate with target book specification.

        Creates a predicate that evaluates whether the robot is currently
        grasping a specific book or any book from a set of targets.

        Args:
            books: Target specification - supports multiple formats:
                  - Book: Single Book object to check for grasping
                  - str: Book name to look up in environment
                  - list[Book | str]: Multiple targets; predicate succeeds if any is grasped
            env: Environment to use (StudyRoomEnv | None); defaults to current environment

        Raises:
            ValueError: If "book" placeholder is used but no object is grasped
            TypeError: If unsupported target type is provided
        """
        if env is None:
            env = get_current_env()
            if env is None:
                raise ValueError(
                    "No environment provided and no current environment set"
                )
            if not isinstance(env, StudyRoomEnv):
                raise TypeError(
                    f"Grasped predicate only supports StudyRoomEnv, got {type(env)}"
                )
        self._env = env

        # Convert to list[Book] uniformly
        self._objs: list[Book] = []

        for item in books:
            if isinstance(item, Book):
                self._objs.append(item)
            else:
                LOGGER.warning(
                    "Grasped predicate got unsupported type %s for %s", type(item), item
                )

    def is_satisfied(self) -> bool:
        """Return True if the grasped object matches any target book."""
        obj = self._env.get_grasped_object()
        if obj is None:
            return False
        return any(obj.name == b.name for b in self._objs)

    def __call__(self) -> Any:
        """Callable wrapper for satisfaction check."""
        return self.is_satisfied()


@sym_predicate()
class AtSpace:
    """Predicate that checks whether a grasped book is at a target space."""

    def __init__(
        self,
        spaces: list,
        pose: str = "any",
        *,
        env: StudyRoomEnv | None = None,
    ):
        """Initialize AtSpace predicate with candidate spaces and pose constraint."""
        if env is None:
            env = get_current_env()
            if env is None:
                raise ValueError(
                    "No environment provided and no current environment set"
                )
            if not isinstance(env, StudyRoomEnv):
                raise TypeError(
                    f"Grasped predicate only supports StudyRoomEnv, got {type(env)}"
                )
        self._env = env

        self._objs: list[ShelfSpace] = []

        for item in spaces:
            if isinstance(item, ShelfSpace):
                self._objs.append(item)
            else:
                LOGGER.warning(
                    "AtSpace predicate got unsupported type %s for %s",
                    type(item),
                    item,
                )

        self._subj: Book = env.get_grasped_object()
        if not isinstance(self._subj, Book):
            LOGGER.warning(
                "AtSpace predicate got unsupported type %s for %s",
                type(self._subj),
                self._subj,
            )

        self._pose_constraint = pose

    @staticmethod
    def check_pose_constraint(subj, pose_constraint) -> bool:
        """Evaluate pose constraint (vertical/horizontal/tilted/any) for a book."""
        pose_constraint = canonicalize_place_pose_constraint(str(pose_constraint))
        if pose_constraint == "any":
            return True
        normal = get_current_face_normal(subj, BookFace.TOP_EDGE)
        normal = np.asarray(normal, dtype=float)
        norm = np.linalg.norm(normal)
        if norm <= 1e-8:
            return False
        z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
        cos_angle = np.clip(np.dot(normal, z_axis) / norm, -1.0, 1.0)
        angle_z = np.degrees(np.arccos(cos_angle))
        return match_place_pose_constraint(angle_z, pose_constraint)

    @staticmethod
    def check_position_constraint(subj: UsdObject, obj: ShelfSpace) -> bool:
        """Check if subject's position lies inside the given shelf space."""
        space_obb = obj.get_obb()
        pos = subj.get_obb().center
        is_in, _ = point_to_obb(space_obb, pos)
        return is_in
    
    def _is_satisfied_single(self, subj: UsdObject, obj: ShelfSpace) -> bool:
        """Validate both position and pose for a single space."""
        if not self.check_position_constraint(subj, obj):
            return False

        if not self.check_pose_constraint(subj, self._pose_constraint):
            return False

        return True

    def is_satisfied(self) -> bool:
        """Return True if the grasped object satisfies constraints in any space."""
        try:
            return any(
                self._is_satisfied_single(self._subj, obj)
                for obj in self._objs
            )
        except Exception as e:
            LOGGER.error(e)
            return False

    def __call__(self) -> Any:
        """Callable wrapper for satisfaction check."""
        return self.is_satisfied()
