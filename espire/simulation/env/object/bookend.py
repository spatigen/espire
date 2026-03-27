"""Bookend object wrapper with fixed-size OBB support."""

from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.simulation.env.core.object import SingleRigidObject
from espire.simulation.utils.geometry.spatial_transform import OrientedBBox


class Bookend(SingleRigidObject):
    """Rigid bookend object with size-based OBB for planning."""

    _DEFAULT_OBSTACLE_SHRINK = 0.005
    _DENSITY = 4000.0

    def __init__(
        self,
        name: str,
        prim_path: str,
        usd_path: str,
        size: Sequence[float],
        config: dict[str, Any] | None = None,
        pose_anchor: str = "base_center",
    ):
        """Initialize a rigid bookend with explicit size and pose anchor."""
        super().__init__(name, prim_path, usd_path, config or {})
        if len(size) != 3:
            raise ValueError("Bookend size must be length-3 (L, W, H).")
        self.size_x = float(size[0])
        self.size_y = float(size[1])
        self.size_z = float(size[2])
        self.pose_anchor = pose_anchor
        self.set_obstacle_shrink(self._DEFAULT_OBSTACLE_SHRINK)

    def get_obb(self) -> OrientedBBox:
        """Return oriented bounding box using fixed configured size."""
        pos, ori = self.prim.get_world_pose()
        rot = R.from_quat(ori, scalar_first=True)
        if self.pose_anchor == "support_face":
            local_offset = np.array([self.size_x / 2, 0.0, self.size_z / 2])
        else:
            local_offset = np.array([0.0, 0.0, self.size_z / 2])
        pos = pos + rot.apply(local_offset)
        return OrientedBBox(
            center=pos,
            axes=rot,
            half_extent=(self.size_x / 2, self.size_y / 2, self.size_z / 2),
        )
