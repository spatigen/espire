"""Decoration object wrappers used by the simulation environment."""

import numpy as np
from typing import Any
from scipy.spatial.transform import Rotation as R

from espire.simulation.env.core.object import UsdObject, SingleRigidObject
from espire.simulation.utils.geometry.spatial_transform import OrientedBBox


class FixedDecoration(UsdObject):
    """Static decoration backed by a USD transform prim."""

    # Forward: local X+, Up: local Z+
    def __init__(
        self, name: str, prim_path: str, usd_path: str, config: dict[str, Any]
    ):
        """Initialize a static decoration object from USD assets."""
        super().__init__(name, prim_path, usd_path, config)
        if "Directed" in config["Deco"] and config["Deco"]["Directed"]:
            # TODO: allow custom forward direction
            self._forward = np.array([1.0, 0.0, 0.0])
            self._directed = True
        else:
            self._forward = None
            self._directed = False

        self.size_x = config["Deco"]["Size"]["SizeX"]
        self.size_y = config["Deco"]["Size"]["SizeY"]
        self.size_z = config["Deco"]["Size"]["SizeZ"]
        self.tags = config.get("Tags", [])

    @property
    def is_directed(self) -> bool:
        """Return True when the decoration has a preferred facing direction."""
        return self._directed

    def get_obb(self) -> OrientedBBox:
        """Return oriented bounding box sized from the config and current pose."""
        pos, ori = self.prim.get_world_pose()
        rot = R.from_quat(ori, scalar_first=True)
        delta_h = R.apply(rot, np.array([0.0, 0.0, self.size_z / 2]))
        pos += delta_h
        return OrientedBBox(
            center=pos,
            axes=rot,
            half_extent=(self.size_x / 2, self.size_y / 2, self.size_z / 2),
        )


class RigidDecoration(SingleRigidObject):
    """Rigid-body decoration that can participate in simulation."""

    def __init__(
        self, name: str, prim_path: str, usd_path: str, config: dict[str, Any]
    ):
        """Initialize a rigid decoration with optional facing direction."""
        super().__init__(name, prim_path, usd_path, config)
        if "Directed" in config["Deco"] and config["Deco"]["Directed"]:
            # TODO: allow custom forward direction
            self._directed = True
            self._forward = np.array([1.0, 0.0, 0.0])
        else:
            self._directed = False
            self._forward = None
        self.size_x = config["Deco"]["Size"]["SizeX"]
        self.size_y = config["Deco"]["Size"]["SizeY"]
        self.size_z = config["Deco"]["Size"]["SizeZ"]
        self.tags = config.get("Tags", [])

    @property
    def is_directed(self) -> bool:
        """Return True when the decoration should keep its facing."""
        return self._directed

    def get_obb(self) -> OrientedBBox:
        """Return oriented bounding box for the rigid decoration."""
        pos, ori = self.prim.get_world_pose()
        rot = R.from_quat(ori, scalar_first=True)
        delta_h = R.apply(rot, np.array([0.0, 0.0, self.size_z / 2]))
        pos += delta_h
        return OrientedBBox(
            center=pos,
            axes=rot,
            half_extent=(self.size_x / 2, self.size_y / 2, self.size_z / 2),
        )
