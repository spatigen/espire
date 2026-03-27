"""Table support object definitions."""

from __future__ import annotations

from typing import Any, Sequence


from espire.simulation.env.core.object import SupportObject


class Table(SupportObject):
    """Table support object with cached size and facing metadata."""

    def __init__(
        self, name: str, prim_path: str, usd_path: str, config: dict[str, Any]
    ):
        """Initialize table size metadata from the config."""
        super().__init__(name, prim_path, usd_path, config)
        self.size_x = config["Table"]["SizeX"]
        self.size_y = config["Table"]["SizeY"]
        self.height = config["Table"]["Height"]
        self.facing = [1, 0, 0]
        self._forward = [1, 0, 0]

    def set_pose(
        self, x_distance: float, y_offset: float, facing: Sequence[float]
    ) -> None:
        """Set the table pose and keep the cached facing in sync."""
        super().set_pose(x_distance, y_offset, facing)
        self.facing = facing
