"""Core simulation object wrappers and geometric helpers."""

import math
import os
import random
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

from espire.simulation.utils.geometry.spatial_transform import axes_to_rotation
from espire.simulation.utils.geometry.spatial_transform import OrientedBBox
from espire.simulation.utils.geometry.surface_placement import (
    SupportSurfaceGrid,
)
from espire.utils.logger import get_logger
from espire.utils.path import get_assets_path, get_root_path

try:
    from isaacsim.core.api.objects import VisualCuboid
    from isaacsim.core.prims import SingleRigidPrim, SingleXFormPrim, SingleGeometryPrim
    from isaacsim.core.utils.bounds import (
        compute_aabb,
        compute_obb,
        create_bbox_cache,
    )
    from isaacsim.core.utils.prims import set_prim_visibility
    from isaacsim.core.utils.semantics import add_update_semantics
    from isaacsim.core.utils.stage import (
        add_reference_to_stage,
    )
    from pxr import Usd, PhysxSchema
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


class GroundableBox(ABC):
    """Abstract interface for objects that can be grounded or targeted."""

    @abstractmethod
    def get_name(self) -> str:
        """Return the unique name for this groundable object."""
        pass

    @abstractmethod
    def get_prim(self) -> SingleXFormPrim | SingleGeometryPrim | SingleRigidPrim:
        """Return the underlying USD prim wrapper for this object."""
        pass

    @abstractmethod
    def get_obb(self) -> OrientedBBox:
        """Return the oriented bounding box used for placement/queries."""
        pass

    def ensure_visible(self):
        """Make the prim visible in the stage if it was hidden."""
        pass

    def ensure_invisible(self):
        """Hide the prim in the stage if it was visible."""
        pass

    def __repr__(self) -> str:
        """Return string representation of the object.

        Returns:
            String representation showing object name
        """
        return f"Room({self.get_name()})"


class UsdObject:
    """Base class for USD objects in the simulation environment.

    This class handles the loading, scaling, and basic manipulation of USD objects
    in the Isaac Sim environment.
    """

    LOGGER = get_logger(__qualname__)

    def __init__(
        self,
        name: str,
        prim_path: str,
        usd_path: str,
        config: dict[str, Any],
        *,
        z_as_up: bool = True,
    ):
        """Initialize a USD object.

        Args:
            name: Name identifier for the object
            prim_path: USD primitive path where the object will be placed
            usd_path: Path to the USD file containing the object model
            config: Configuration dictionary containing object settings
            z_as_up: True if the object's +Z axis should be treated as up
        """
        self.name: str = name
        self.prim_path: str = prim_path
        add_reference_to_stage(usd_path, prim_path)
        scale_ratio = config.get("DefaultUnitScale", 1.0)
        scale = config.get("DefaultScale", [1.0, 1.0, 1.0])
        scale = [x * scale_ratio for x in scale]
        self.prim: SingleXFormPrim = SingleXFormPrim(prim_path, name)
        self.scalar_prim: SingleXFormPrim | None = self._find_scalar_prim(
            self.prim.prim
        )
        self._set_scale(scale)
        add_update_semantics(self.prim.prim, self.name)

        self.default_material_path: str | None = config.get("DefaultVisualMaterialPath")
        self.colorable_surface_path: str | None = config.get("ColorableSurfacePath")

        if z_as_up:
            self._up = np.array([0, 0, 1])
        self._forward: np.ndarray | None = None
        # optional shrink applied when exporting as obstacle (per half-extent).
        self._obstacle_shrink: float = 0.0

    def __repr__(self) -> str:
        """Return string representation of the object.

        Returns:
            String representation showing object name
        """
        return f"Object({self.name})"

    @classmethod
    def _find_scalar_prim(cls, prim: Usd.Prim) -> SingleXFormPrim | None:
        """Recursively find a scalar primitive within the USD hierarchy.

        Args:
            prim: The USD prim to search within

        Returns:
            SingleXFormPrim if found, None otherwise
        """
        if prim.GetName() == "Scalar":
            return SingleXFormPrim(prim.GetPath().pathString, prim.GetName())
        for child in prim.GetChildren():
            result = cls._find_scalar_prim(child)
            if result:
                return result
        return None

    def get_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the world position and orientation of the object.

        Returns:
            A tuple containing:
            - position: 3D world position as numpy array
            - orientation: Quaternion orientation as numpy array
        """
        return self.prim.get_world_pose()

    def _set_scale(self, scale: list[float]) -> None:
        """Set the scale of the object.

        Args:
            scale: list of scale factors for [x, y, z] axes
        """
        if self.scalar_prim:
            self.scalar_prim.set_local_scale(scale)
        else:
            self.prim.set_local_scale(scale)

    def _delta_scale(self, scale: list[float]) -> None:
        """Apply relative scaling to the object.

        Args:
            scale: list of scale multipliers for [x, y, z] axes
        """
        if self.scalar_prim:
            old_scale = self.scalar_prim.get_local_scale()
        else:
            old_scale = self.prim.get_local_scale()
        new_scale = [old_scale[i] * scale[i] for i in range(3)]
        self._set_scale(new_scale)

    def initialize(self) -> None:
        """Initialize the object in the simulation.

        This method should be called after the object is properly configured.
        """
        self.prim.initialize()

    @classmethod
    def load_config_from_directory(
        cls, directory: str | Path
    ) -> tuple[str, dict[str, Any]]:
        """Load USD object configuration from a directory.

        Args:
            directory: Path to directory containing info.yml configuration file

        Returns:
            A tuple containing:
            - usd_path: Path to the USD model file
            - config: Configuration dictionary loaded from info.yml
        """
        p = Path(directory)
        if not p.is_absolute():
            asset_path = get_assets_path() / p
            if asset_path.exists():
                p = asset_path
            else:
                warnings.warn(
                    f"[load_config_from_directory] Path not found under assets: {asset_path}, trying root path."
                )
                p = get_root_path() / p

        with open(p / "info.yml", "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
        usd_path = str(p / config["UsdPath"])
        return usd_path, config

    def get_aabb(self) -> tuple[float, float, float, float, float, float]:
        """Get the axis-aligned bounding box of the object.

        Returns:
            tuple of (min_x, min_y, min_z, max_x, max_y, max_z)
        """
        bbox_cache = create_bbox_cache()
        return compute_aabb(bbox_cache, self.prim_path)

    def get_obb(self) -> OrientedBBox:
        """Get the oriented bounding box of the object.

        Returns:
            OrientedBBox containing center, rotation, and half-extents
        """
        bbox_cache = create_bbox_cache()
        center, r_matrix, half_extent = compute_obb(bbox_cache, self.prim_path)
        return OrientedBBox(center, R.from_matrix(r_matrix), half_extent)

    def set_obstacle_shrink(self, shrink: float) -> None:
        """Shrink obstacle half-extents when exporting to planner."""
        self._obstacle_shrink = max(0.0, float(shrink))

    def as_obstacle(self) -> tuple[str, dict[str, Any]]:
        """Convert object to obstacle representation for collision detection.

        Returns:
            A tuple containing:
            - obstacle_type: String identifying obstacle type ("cuboid")
            - obstacle_data: Dictionary with dimensions and pose information
        """
        centroid, rotation, half_extent = self.get_obb()
        quat = rotation.as_quat(scalar_first=True)
        half_extent = np.maximum(np.array(half_extent) - self._obstacle_shrink, 0.0)
        data = {
            "dims": (half_extent * 2 + 2e-3).tolist(),
            "pose": [*centroid.tolist(), *quat.tolist()],
        }
        return "cuboid", data

    def get_axes_aligned_size(self) -> tuple[float, float, float]:
        """Get the axis-aligned dimensions of the object.

        Returns:
            tuple of (width, depth, height) dimensions
        """
        min_x, min_y, min_z, max_x, max_y, max_z = self.get_aabb()
        return max_x - min_x, max_y - min_y, max_z - min_z

    def get_local_pos_height(self) -> float:
        """Get the height of the object's bottom from world origin.

        Returns:
            Height of object bottom above world origin
        """
        min_z = self.get_aabb()[2]
        pos_z = self.prim.get_world_pose()[0][2]
        return pos_z - min_z

    def get_distance_to_border(self, direction: np.ndarray) -> float:
        """Calculate distance from object center to border in given direction.

        Args:
            direction: 3D direction vector (will be normalized)

        Returns:
            Distance to object border in specified direction

        Raises:
            ValueError: If object position is outside its oriented bounding box
        """
        centroid, axes, half_extents = self.get_obb()
        origin = self.prim.get_world_pose()[0]

        local_origin = np.array(
            [
                np.dot(origin - centroid, axes[0]),
                np.dot(origin - centroid, axes[1]),
                np.dot(origin - centroid, axes[2]),
            ]
        )

        if (
            abs(local_origin[0]) > half_extents[0]
            or abs(local_origin[1]) > half_extents[1]
            or abs(local_origin[2]) > half_extents[2]
        ):
            raise ValueError("Object position is out of OBB???")

        local_dir = np.array(
            [
                np.dot(direction, axes[0]),
                np.dot(direction, axes[1]),
                np.dot(direction, axes[2]),
            ]
        )

        distances = []
        for i in range(3):
            if abs(local_dir[i]) < 1e-10:
                continue
            t1 = (-half_extents[i] - local_origin[i]) / local_dir[i]
            t2 = (half_extents[i] - local_origin[i]) / local_dir[i]
            if t1 > 0:
                distances.append(t1)
            if t2 > 0:
                distances.append(t2)
        return min(distances)

    def get_forward(self) -> np.ndarray | None:
        """Return the normalized forward vector projected onto the XY plane."""
        if self._forward is None:
            self.LOGGER.error("[get_forward] Missing _forward attribute.")
            return None

        raw_forward = self._forward
        _, ori = self.get_world_pose()
        rot = R.from_quat(ori, scalar_first=True)
        forward = rot.apply(raw_forward)

        norm = np.linalg.norm(forward)
        if norm < 1e-8:
            self.LOGGER.error("[get_forward] Forward vector too small: %s", forward)
            return None

        forward /= norm
        x, y, z = forward

        # reject if steeper than 45°
        if abs(z) > math.sqrt(x * x + y * y):
            self.LOGGER.error(
                "[get_forward] Forward too steep (>45°). vec=%s", np.round(forward, 3)
            )
            return None

        # directly project and normalize in-plane
        result = np.array([x, y, 0.0])
        result /= np.linalg.norm(result)
        return result

    def get_up(self) -> np.ndarray:
        """Return the world up vector."""
        return np.array([0.0, 0.0, 1.0])

    def get_axes(self) -> tuple[np.ndarray, R] | None:
        """Return world pose and rotation axes derived from forward/up vectors."""
        if self.get_forward() is None or self.get_up() is None:
            return None
        pos, _ = self.get_world_pose()
        rotation = axes_to_rotation(self.get_forward(), self.get_up())
        return pos, rotation


class SupportObject(UsdObject):
    """Base class for objects that can support other objects on their surface.

    This class extends UsdObject to provide surface placement functionality
    for objects like tables, shelves, and other supporting surfaces.
    """

    surface_checker: "SupportSurfaceGrid"
    height: float
    size_x: float
    center_x: float
    size_y: float
    center_y: float
    _initialized: bool

    def __init__(
        self, name: str, prim_path: str, usd_path: str, config: dict[str, Any]
    ):
        """Initialize a supporter object.

        Args:
            name: Name identifier for the object
            prim_path: USD primitive path where the object will be placed
            usd_path: Path to the USD file containing the object model
            config: Configuration dictionary containing object settings
        """
        super().__init__(name, prim_path, usd_path, config)
        self._initialized: bool = False

    def as_obstacle(self) -> tuple[str, dict[str, Any]]:
        """Convert supporter object to obstacle representation.

        Returns:
            A tuple containing:
            - obstacle_type: String identifying obstacle type ("cuboid")
            - obstacle_data: Dictionary with dimensions and pose information
        """
        data = {
            "dims": [self.size_x, self.size_y, self.height],
            "pose": [self.center_x, self.center_y, self.height / 2, 1, 0, 0, 0],
        }
        return "cuboid", data

    def initialize(self) -> None:
        """Initialize the supporter object and create surface checker.

        This method sets up the surface grid for object placement calculations.
        """
        super().initialize()
        pos = self.get_world_pose()[0]
        self.center_x = float(pos[0])
        self.center_y = float(pos[1])

        self._initialized = True
        ranges = (
            self.center_x - self.size_x / 2,
            self.center_y - self.size_y / 2,
            self.center_x + self.size_x / 2,
            self.center_y + self.size_y / 2,
        )
        self.surface_checker = SupportSurfaceGrid(
            supporter_prefix=self.prim_path,
            ranges=ranges,
            height=self.height,
        )

    def scale_to(self, x: float, y: float, z: float) -> None:
        """Scale the supporter object to specified dimensions.

        Args:
            x: New width dimension
            y: New depth dimension
            z: New height dimension

        Raises:
            RuntimeError: If attempting to scale after initialization
        """
        if self._initialized:
            raise RuntimeError("Do not scale after initialized")
        old_x, old_y, old_z = self.get_axes_aligned_size()
        x_ratio = x / old_x
        y_ratio = y / old_y
        z_ratio = z / old_z

        self._delta_scale([x_ratio, y_ratio, z_ratio])
        self.size_x = x
        self.size_y = y
        self.height = z

    def set_pose(
        self, x_distance: float, y_offset: float, facing: Sequence[float]
    ) -> None:
        """Set the supporter pose from the requested offset and facing."""
        cx = x_distance + self.size_x / 2
        cy = y_offset

        fwd = np.asarray(facing, dtype=float)
        if fwd.size >= 2:
            forward = np.array([fwd[0], fwd[1], 0.0], dtype=float)
        else:
            forward = np.array([-1.0, 0.0, 0.0], dtype=float)

        if not np.isfinite(forward).all() or np.linalg.norm(forward) < 1e-8:
            forward = np.array([-1.0, 0.0, 0.0], dtype=float)
        else:
            forward = forward / np.linalg.norm(forward)

        rotation = axes_to_rotation(forward, np.array([0.0, 0.0, 1.0]))
        orientation = rotation.as_quat(scalar_first=True)

        self.prim.set_world_pose(position=[cx, cy, 0], orientation=orientation)

    def get_labeled_layout_placement(
        self, placement: str, obj_x: float, obj_y: float
    ) -> tuple[float, float]:
        """Calculate placement position for an object on the supporter surface.

        Args:
            placement: Placement label (far_left, far_right, far_middle, far,
                         middle_left, middle_right, middle)
            obj_x: Object width dimension
            obj_y: Object depth dimension

        Returns:
            A tuple containing (x, y) coordinates for object placement

        Raises:
            AssertionError: If placement label is not recognized
        """
        assert placement in [
            "far_left",
            "far_right",
            "far_middle",
            "far",
            "middle_left",
            "middle_right",
            "middle",
        ]
        upper_x = self.center_x + self.size_x / 2 - obj_x / 2
        lower_x = self.center_x - self.size_x / 2 + obj_x / 2
        upper_y = self.center_y + self.size_y / 2 - obj_y / 2
        lower_y = self.center_y - self.size_y / 2 + obj_y / 2
        match placement:
            case "far_left":
                x, y = upper_x, upper_y
            case "far_right":
                x, y = upper_x, lower_y
            case "far_middle":
                x, y = upper_x, (upper_y + lower_y) / 2
            case "far":
                x, y = upper_x, random.uniform(lower_y, upper_y)
            case "middle_left":
                x, y = lower_x, upper_y
            case "middle_right":
                x, y = lower_x, lower_y
            case "middle":
                x, y = (lower_x + upper_x) / 2, (upper_y + lower_y) / 2

        return x, y


class SingleRigidObject(UsdObject):
    """Base class for rigid body objects in the simulation.

    This class extends UsdObject to provide physics simulation capabilities
    for rigid body objects.
    """

    _DEFAULT_OBSTACLE_SHRINK = 0.003
    _DENSITY = 2000.0

    def __init__(
        self, name: str, prim_path: str, usd_path: str, config: dict[str, Any]
    ):
        """Initialize a rigid body object.

        Args:
            name: Name identifier for the object
            prim_path: USD primitive path where the object will be placed
            usd_path: Path to the USD file containing the object model
            config: Configuration dictionary containing object settings
        """
        super().__init__(name, prim_path, usd_path, config)
        self.set_obstacle_shrink(self._DEFAULT_OBSTACLE_SHRINK)
        self._initialized: bool = False

    def scale_to(self, x: float, y: float, z: float) -> None:
        """Scale the rigid body object to specified dimensions.

        Args:
            x: New width dimension
            y: New depth dimension
            z: New height dimension

        Raises:
            RuntimeError: If attempting to scale after initialization
        """
        if self._initialized:
            raise RuntimeError("Do not scale after initialized")
        old_x, old_y, old_z = self.get_axes_aligned_size()
        x_ratio = (x - 1e-3) / old_x
        y_ratio = (y - 1e-3) / old_y
        z_ratio = (z - 1e-3) / old_z
        old_h = self.get_local_pos_height()
        self._delta_scale([x_ratio, y_ratio, z_ratio])
        pos, _ = self.prim.get_world_pose()
        pos[2] += (z_ratio - 1) * old_h
        self.prim.set_world_pose(position=pos)

    def initialize(self) -> None:
        """Initialize the rigid body object for physics simulation.

        This method converts the object to a rigid body prim with physics properties.
        """
        if not self._initialized:
            super().initialize()
            self.prim = SingleRigidPrim(
                self.prim_path, self.name, density=self._DENSITY
            )

            rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(self.prim.prim)
            rb_api.CreateLinearDampingAttr().Set(0.05)
            rb_api.CreateAngularDampingAttr().Set(3)
            self._initialized = True

    def get_rigid_prim(self) -> SingleRigidPrim | None:
        """Return the rigid prim after initialization, otherwise None."""
        if self._initialized:
            return self.prim

        return None


class ReferenceBox(GroundableBox):
    """A target position box for visualizing target locations.

    This class represents a visual target box that can be used to
    visualize target positions for robot manipulation tasks.
    """

    def __init__(
        self, obb: OrientedBBox, prim_path: str = "/World/target_pos", name="target_pos"
    ):
        """Initialize a target box.

        Args:
            obb: Oriented bounding box defining the target position and size
            prim_path: USD primitive path for the target box
            name: Name identifier for the target box
        """
        self._obb = obb
        self._box = VisualCuboid(
            prim_path=prim_path,
            name=name,
            position=obb.center,
            orientation=obb.axes.as_quat(scalar_first=True),
            scale=[2 * x for x in obb.half_extent],
            visible=True,
        )
        add_update_semantics(self._box.prim, name)

    def get_name(self):
        """Get the name of the target box.

        Returns:
            Name string of the target box
        """
        return self._box.name

    def get_prim(self):
        """Get the USD primitive of the target box.

        Returns:
            USD primitive object
        """
        return self._box

    def get_obb(self):
        """Get the oriented bounding box of the target.

        Returns:
            OrientedBBox object
        """
        return self._obb

    def ensure_invisible(self):
        """Ensure the target box is invisible."""
        set_prim_visibility(self.get_prim().prim, visible=False)

    def ensure_visible(self):
        """Ensure the target box is visible."""
        set_prim_visibility(self.get_prim().prim, visible=True)
