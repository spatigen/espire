"""Debug drawing and visualization utilities for the ESR simulation framework.

This module provides utilities for:
- Drawing 3D geometric shapes and areas
- Visualizing oriented bounding boxes and spatial relationships
- Debug drawing for simulation planning and execution

All functions support debug visualization through Isaac Sim's debug drawing interface.
"""

from __future__ import annotations

from itertools import product
import os
from typing import Literal, Protocol

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.simulation.utils.geometry.spatial_transform import OrientedBBox

try:
    pass
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


class DrawInterface(Protocol):
    """Protocol for debug drawing interface in Isaac Sim.

    This protocol defines the expected interface for debug drawing objects
    that can draw points and lines in the 3D simulation environment.
    """

    def draw_points(self, points: np.ndarray, colors: list, sizes: list) -> None:
        """Draw points in 3D space.

        Args:
            points: Array of 3D point coordinates
            colors: list of RGBA color tuples
            sizes: list of point sizes
        """
        ...

    def draw_lines(
        self,
        points0: list[np.ndarray],
        points1: list[np.ndarray],
        colors: list,
        sizes: list,
    ) -> None:
        """Draw lines between pairs of points.

        Args:
            points0: list of starting points
            points1: list of ending points
            colors: list of RGBA color tuples
            sizes: list of line sizes
        """
        ...


# ---------------------------------------------------------------------------
# Axes/planes helpers
# ---------------------------------------------------------------------------

_POS_RED = (1.0, 0.0, 0.0, 0.4)  # positive side
_NEG_GREEN = (0.0, 1.0, 0.0, 0.4)  # negative side
_BLUE = (0.0, 0.0, 1.0, 1.0)


def _lift_xy_if_needed(origin: np.ndarray, rot: R, lift_height: float) -> np.ndarray:
    """
    Lift the XY drawing plane by `lift_height` when origin.z is near zero.

    The lift is applied along local +Z of the given rotation to keep visuals above ground.
    """
    if abs(float(origin[2])) <= 1e-6:
        return origin + rot.apply(np.array([0.0, 0.0, lift_height]))
    return origin


def _grid_points_in_plane(
    plane_axes: Literal["xy", "yz", "xz"],
    size: float,
    spacing: float,
) -> tuple[np.ndarray, int, int, int]:
    """
    Create a regular grid of local points lying in the specified plane, centered at (0,0,0).

    Returns:
      points_local: (N, 3) local coordinates
      u_axis_idx, v_axis_idx, split_axis_idx: indices for u, v, and the split/comparison axis
    NOTE:
      - 'plane_axes' defines which two coordinates vary; the remaining axis is fixed to 0.
      - We do NOT color by the normal axis; we'll color by a chosen 'split axis'
        (X or Y or Z depending on the function).
    """
    if plane_axes == "xy":
        u_idx, v_idx = 0, 1  # vary X, Y
        split_idx_default = 1  # (often we color by ±Y on XY)
    elif plane_axes == "xz":
        u_idx, v_idx = 0, 2  # vary X, Z
        split_idx_default = 0  # (e.g., sometimes ±X on XZ)
    elif plane_axes == "yz":
        u_idx, v_idx = 1, 2  # vary Y, Z
        split_idx_default = 2  # (e.g., ±Z on YZ)
    else:
        raise ValueError(f"Invalid plane_axes: {plane_axes}")

    num = int(np.floor((2 * size) / spacing)) + 1
    u_vals = np.linspace(-size, size, num)
    v_vals = np.linspace(-size, size, num)

    pts = np.zeros((num * num, 3), dtype=float)
    k = 0
    for u in u_vals:
        for v in v_vals:
            pts[k, u_idx] = u
            pts[k, v_idx] = v
            k += 1
    return pts, u_idx, v_idx, split_idx_default


def _draw_plane_axes(
    draw: DrawInterface,
    origin_world: np.ndarray,
    rot: R,
    plane_axes: Literal["xy", "yz", "xz"],
    size: float,
) -> None:
    """Draw the blue cross axes for the plane."""
    if plane_axes == "xy":
        idx_u, idx_v = 0, 1
    elif plane_axes == "xz":
        idx_u, idx_v = 0, 2
    else:  # "yz"
        idx_u, idx_v = 1, 2

    u_dir = np.zeros(3)
    u_dir[idx_u] = size
    v_dir = np.zeros(3)
    v_dir[idx_v] = size

    u_w = rot.apply(u_dir)
    v_w = rot.apply(v_dir)

    p0 = [origin_world - u_w, origin_world - v_w]
    p1 = [origin_world + u_w, origin_world + v_w]
    draw.draw_lines(p0, p1, [_BLUE, _BLUE], [2.0, 2.0])


def _color_by_axis_sign(values: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Map split-axis values to red/green colors, treating zero as positive."""
    colors: list[tuple[float, float, float, float]] = []
    for v in values:
        if v >= 0.0:
            colors.append(_POS_RED)
        else:
            colors.append(_NEG_GREEN)
    return colors


def _draw_colored_plane_points(
    draw: DrawInterface,
    origin_world: np.ndarray,
    rot: R,
    local_points: np.ndarray,
    split_axis_idx: int,
    point_size: float = 2.0,
) -> None:
    """Draw local grid points in world space colored by a chosen split-axis sign."""
    world_points = rot.apply(local_points) + origin_world  # (N, 3)
    split_values = local_points[:, split_axis_idx]
    colors = _color_by_axis_sign(split_values)
    sizes = [point_size] * len(colors)
    draw.draw_points(world_points, colors, sizes)


def draw_xy_left_right_plane(
    draw: DrawInterface,
    axes_tuple: tuple[np.ndarray, R] | None,
    *,
    plane_size: float = 3.0,
    point_spacing: float = 0.05,
    lift_if_ground_z_to: float = 0.8,
    point_size: float = 2.0,
) -> None:
    """
    Draw an XY plane colored by left/right (±Y).

      - Red  = +Y (left, in a standard right-handed frame where X forward, Y left)
      - Green= -Y (right)
    If the world Z of the plane origin is ~0, the plane is lifted by +0.8 along local +Z.
    """
    if axes_tuple is None:
        return
    origin, rot = axes_tuple

    origin = _lift_xy_if_needed(origin, rot, lift_if_ground_z_to)
    _draw_plane_axes(draw, origin, rot, "xy", plane_size)

    pts_local, _, _, _ = _grid_points_in_plane("xy", plane_size, point_spacing)
    split_axis_idx = 1  # color by ±Y on XY
    _draw_colored_plane_points(draw, origin, rot, pts_local, split_axis_idx, point_size)


def draw_xy_front_back_plane(
    draw: DrawInterface,
    axes_tuple: tuple[np.ndarray, R] | None,
    *,
    plane_size: float = 3.0,
    point_spacing: float = 0.05,
    lift_if_ground_z_to: float = 0.8,
    point_size: float = 2.0,
) -> None:
    """
    Draw an XY plane colored by front/back (±X).

      - Red  = +X (front)
      - Green= -X (back)
    If the world Z of the plane origin is ~0, the plane is lifted by +0.8 along local +Z.
    """
    if axes_tuple is None:
        return
    origin, rot = axes_tuple

    origin = _lift_xy_if_needed(origin, rot, lift_if_ground_z_to)
    _draw_plane_axes(draw, origin, rot, "xy", plane_size)

    pts_local, _, _, _ = _grid_points_in_plane("xy", plane_size, point_spacing)
    split_axis_idx = 0  # color by ±X on XY
    _draw_colored_plane_points(draw, origin, rot, pts_local, split_axis_idx, point_size)


def draw_yz_up_down_plane(
    draw: DrawInterface,
    axes_tuple: tuple[np.ndarray, R] | None,
    *,
    plane_size: float = 3.0,
    point_spacing: float = 0.05,
    point_size: float = 2.0,
) -> None:
    """
    Draw a YZ plane colored by up/down (±Z).

      - Red  = +Z (up)
      - Green= -Z (down)
    This plane is orthogonal to local X. No lifting rule is applied here.
    """
    if axes_tuple is None:
        return
    origin, rot = axes_tuple

    _draw_plane_axes(draw, origin, rot, "yz", plane_size)

    pts_local, _, _, _ = _grid_points_in_plane("yz", plane_size, point_spacing)
    split_axis_idx = 2  # color by ±Z on YZ
    _draw_colored_plane_points(draw, origin, rot, pts_local, split_axis_idx, point_size)


def _draw_coordinate_axes(
    draw: DrawInterface,
    position: np.ndarray,
    rotation: R,
    length: float,
    linewidth: float,
) -> None:
    """Draw coordinate axes for an arbitrary position and rotation.

    Args:
        draw: Debug draw interface
        position: Origin position for axes
        rotation: Rotation defining axes orientation
        length: Length of each axis
        linewidth: Line width
    """
    # Define axis directions in local coordinate system
    x_direction = np.array([length, 0, 0])
    y_direction = np.array([0, length, 0])
    z_direction = np.array([0, 0, length])

    # Apply rotation to get world-space directions
    x_world = rotation.apply(x_direction)
    y_world = rotation.apply(y_direction)
    z_world = rotation.apply(z_direction)

    # Calculate axis endpoints
    x_end = position + x_world
    y_end = position + y_world
    z_end = position + z_world

    # Define colors for each axis (standard RGB)
    x_color = (1.0, 0.0, 0.0, 1.0)  # Red for X-axis
    y_color = (0.0, 1.0, 0.0, 1.0)  # Green for Y-axis
    z_color = (0.0, 0.0, 1.0, 1.0)  # Blue for Z-axis

    # Prepare line data
    p0_list = [position, position, position]  # All axes start from origin
    p1_list = [x_end, y_end, z_end]  # End at axis tips
    colors = [x_color, y_color, z_color]  # RGB colors
    widths = [linewidth, linewidth, linewidth]  # Uniform width

    # Draw the axes
    draw.draw_lines(p0_list, p1_list, colors, widths)


def draw_axes(
    draw: DrawInterface,
    axes_tuple: tuple[np.ndarray, R] | None,
    length: float = 1.0,
    linewidth: float = 4.0,
) -> None:
    """Draw coordinate axes from position and rotation tuple.

    Args:
        draw: Debug draw interface from Isaac Sim
        axes_tuple: tuple containing (position, rotation) or None if not available
        length: Length of each axis arrow
        linewidth: Width of the axis lines
    """
    if axes_tuple is None:
        return

    position, rotation = axes_tuple
    _draw_coordinate_axes(draw, position, rotation, length, linewidth)


def draw_distance_circles(
    draw: DrawInterface,
    axes_tuple: tuple[np.ndarray, R] | None,
    distances: list[float],
    plane: str = "xy",
    circle_density: int = 64,
    alpha: float = 0.6,
) -> None:
    """Draw distance circles on specified plane.

    Args:
        draw: Debug draw interface
        axes_tuple: (position, rotation) tuple defining coordinate system
        distances: list of radius values for circles (recommend 2.0+ for far visualization)
        plane: Which plane to draw circles on ('xy', 'xz', 'yz')
        circle_density: Number of points per circle
        alpha: Transparency of the lines
    """
    if axes_tuple is None or not distances:
        return

    position, rotation = axes_tuple

    # Determine which axes to use for the plane
    if plane == "xy":
        u_axis, v_axis = 0, 1  # X, Y axes
    elif plane == "xz":
        u_axis, v_axis = 0, 2  # X, Z axes
    elif plane == "yz":
        u_axis, v_axis = 1, 2  # Y, Z axes
    else:
        raise ValueError(f"Invalid plane: {plane}. Must be 'xy', 'xz', or 'yz'")

    # Draw circles for each distance
    for distance in distances:
        if distance <= 0:
            continue

        # Generate circle points
        angles = np.linspace(0, 2 * np.pi, circle_density, endpoint=False)
        circle_points = []

        for angle in angles:
            # Create point in local coordinates
            local_point = np.zeros(3)
            local_point[u_axis] = distance * np.cos(angle)
            local_point[v_axis] = distance * np.sin(angle)

            # Transform to world coordinates
            world_point = rotation.apply(local_point) + position
            circle_points.append(world_point)

        # Create lines between consecutive points
        p0_list = []
        p1_list = []

        for i in range(len(circle_points)):
            p0 = circle_points[i]
            p1 = circle_points[(i + 1) % len(circle_points)]  # Connect last to first
            p0_list.append(p0)
            p1_list.append(p1)

        # Draw circle in blue
        blue_color = (0.0, 0.0, 1.0, alpha)
        colors = [blue_color] * len(p0_list)
        widths = [2.0] * len(p0_list)

        draw.draw_lines(p0_list, p1_list, colors, widths)


def draw_distance_concentric_circles(
    draw: DrawInterface,
    axes_tuple: tuple[np.ndarray, R] | None,
    max_distance: float = 5.0,
    num_circles: int = 8,
    plane: str = "xy",
    circle_density: int = 64,
    alpha: float = 0.6,
) -> None:
    """Draw concentric circles with automatically calculated distances.

    Args:
        draw: Debug draw interface
        axes_tuple: (position, rotation) tuple defining coordinate system
        max_distance: Maximum radius for outer circle (default 5.0 meters for far visualization)
        num_circles: Number of concentric circles
        plane: Which plane to draw circles on ('xy', 'xz', 'yz')
        circle_density: Number of points per circle
        alpha: Transparency of the lines
    """
    # Calculate distances for concentric circles
    distances = [max_distance * (i + 1) / num_circles for i in range(num_circles)]
    draw_distance_circles(draw, axes_tuple, distances, plane, circle_density, alpha)


def draw_distance_grid(
    draw: DrawInterface,
    axes_tuple: tuple[np.ndarray, R] | None,
    spacing: float = 0.5,
    grid_size: float = 4.0,
    plane: str = "xy",
    alpha: float = 0.3,
) -> None:
    """Draw a grid of lines at regular distances.

    Args:
        draw: Debug draw interface
        axes_tuple: (position, rotation) tuple defining coordinate system
        spacing: Distance between grid lines (default 0.5 meters for far visualization)
        grid_size: Half-size of the grid (default 4.0 meters for far visualization)
        plane: Which plane to draw grid on ('xy', 'xz', 'yz')
        alpha: Transparency of the lines
    """
    if axes_tuple is None:
        return

    position, rotation = axes_tuple

    # Determine which axes to use for the plane
    if plane == "xy":
        u_axis, v_axis = 0, 1  # X, Y axes
    elif plane == "xz":
        u_axis, v_axis = 0, 2  # X, Z axes
    elif plane == "yz":
        u_axis, v_axis = 1, 2  # Y, Z axes
    else:
        raise ValueError(f"Invalid plane: {plane}. Must be 'xy', 'xz', or 'yz'")

    # Generate grid lines
    num_lines = int(grid_size / spacing) + 1

    p0_list = []
    p1_list = []

    # Lines along first axis
    for i in range(-num_lines, num_lines + 1):
        offset = i * spacing
        if abs(offset) > grid_size:
            continue

        # Line start and end in local coordinates
        start_local = np.zeros(3)
        end_local = np.zeros(3)
        start_local[u_axis] = -grid_size
        end_local[u_axis] = grid_size
        start_local[v_axis] = offset
        end_local[v_axis] = offset

        # Transform to world coordinates
        start_world = rotation.apply(start_local) + position
        end_world = rotation.apply(end_local) + position

        p0_list.append(start_world)
        p1_list.append(end_world)

    # Lines along second axis
    for i in range(-num_lines, num_lines + 1):
        offset = i * spacing
        if abs(offset) > grid_size:
            continue

        # Line start and end in local coordinates
        start_local = np.zeros(3)
        end_local = np.zeros(3)
        start_local[u_axis] = offset
        end_local[u_axis] = offset
        start_local[v_axis] = -grid_size
        end_local[v_axis] = grid_size

        # Transform to world coordinates
        start_world = rotation.apply(start_local) + position
        end_world = rotation.apply(end_local) + position

        p0_list.append(start_world)
        p1_list.append(end_world)

    # Draw grid in blue
    blue_color = (0.0, 0.0, 1.0, alpha)
    colors = [blue_color] * len(p0_list)
    widths = [1.0] * len(p0_list)

    draw.draw_lines(p0_list, p1_list, colors, widths)


def draw_area(
    draw: DrawInterface, center: np.ndarray, axes: R, half_extent: np.ndarray
) -> None:
    """Draw a 3D area/region using debug drawing points.

    Args:
        draw: Debug draw interface from Isaac Sim
        center: 3D center position of the area
        axes: Rotation object defining orientation
        half_extent: Half-sizes along each axis
    """
    xr = np.arange(-half_extent[0], half_extent[0], 0.001)
    yr = np.arange(-half_extent[1], half_extent[1], 0.001)
    zr = np.arange(-half_extent[2], half_extent[2], 0.001)
    xv, yv, zv = np.meshgrid(xr, yr, zr, indexing="ij")
    raw_offsets = np.vstack([xv.ravel(), yv.ravel(), zv.ravel()]).T
    points = axes.apply(raw_offsets) + center
    draw.draw_points(points, [[1, 0, 0, 0.5]] * len(points), [2] * len(points))


def draw_gripper(draw: DrawInterface, target: np.ndarray, rotation: R) -> None:
    """Draw a gripper visualization at the specified position and orientation.

    Args:
        draw: Debug draw interface from Isaac Sim
        target: 3D target position for gripper
        rotation: Rotation object defining gripper orientation
    """
    g_p0, g_p1 = _make_gripper(target, rotation)
    draw.draw_lines(g_p0, g_p1, [[0, 1, 0, 1]] * len(g_p0), [5] * len(g_p1))


def _make_gripper(
    target: np.ndarray, rotation: R
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Create gripper visualization geometry.

    Args:
        target: 3D target position for gripper
        rotation: Rotation object defining gripper orientation

    Returns:
        A tuple containing:
        - p0: list of starting points for gripper lines
        - p1: list of ending points for gripper lines
    """
    offsets = [
        np.array([-0.0, 0, 0]),
        np.array([-0.02, 0, 0]),
        np.array([0, -0.02, 0]),
        np.array([0.02, -0.02, 0]),
        np.array([0, 0.02, 0]),
        np.array([0.02, 0.02, 0]),
        np.array([-0.02, 0, -0.02]),
    ]
    points = [target + rotation.apply(o) for o in offsets]
    p0 = [points[0], points[2], points[2], points[4], points[1]]
    p1 = [points[1], points[4], points[3], points[5], points[6]]
    return p0, p1


def draw_box(
    draw: DrawInterface,
    obb: OrientedBBox,
    color_rgb: tuple[float, float, float],
    linewidth: float = 2.0,
    inner_box: bool = False,
    *,
    inner_shrink: float = 0.001,
    outer_expand: float = 0.001,
) -> None:
    """Draw all 12 edges of an OrientedBBox via DebugDraw.draw_lines.

    Args:
        draw: DebugDraw interface from Isaac Sim
        obb: OrientedBBox containing center, axes, and half_extent
        color_rgb: RGB color tuple of floats, e.g. (1,0,0)
        linewidth: Line thickness
        inner_box: Whether to draw an inner box (shrunk from edges)
        inner_shrink: Amount to shrink the inner box from edges
        outer_expand: Amount to expand the outer box from edges
    """
    # Unpack
    center = np.asarray(obb.center, dtype=float).reshape(3)
    half = np.array(obb.half_extent, dtype=float).reshape(3)
    rot: R = obb.axes

    if inner_box:
        shrink = inner_shrink
    else:
        shrink = -outer_expand

    # Local corner offsets (-half/ +half)
    corners_local = np.array(
        list(
            product(
                [-half[0] + shrink, +half[0] - shrink],
                [-half[1] + shrink, +half[1] - shrink],
                [-half[2] + shrink, +half[2] - shrink],
            )
        ),
        dtype=float,
    )  # (8,3)

    # Rotate + translate to world
    corners_world = rot.apply(corners_local) + center  # (8,3)

    # HACK Replacement: Only adjust the lowest 4 points
    if not inner_box:
        # Find the lowest Z value
        z_coords = corners_world[:, 2]
        min_z = np.min(z_coords)

        # For points with Z=min_z, add 2x shrink
        for i in range(len(corners_world)):
            if np.isclose(corners_world[i, 2], min_z):
                corners_world[i, 2] += 2 * shrink

    # 12 edges as index pairs
    edges = [
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (5, 7),
        (6, 7),
    ]

    # Prepare line endpoints as Python tuples
    p0_list, p1_list = [], []
    for i0, i1 in edges:
        p0 = corners_world[i0]
        p1 = corners_world[i1]
        p0_list.append((float(p0[0]), float(p0[1]), float(p0[2])))
        p1_list.append((float(p1[0]), float(p1[1]), float(p1[2])))

    # Color and width lists
    color_rgba = (
        float(color_rgb[0]),
        float(color_rgb[1]),
        float(color_rgb[2]),
        1.0,  # Alpha channel
    )
    colors = [color_rgba] * len(p0_list)
    widths = [float(linewidth)] * len(p0_list)

    # Draw!
    draw.draw_lines(p0_list, p1_list, colors, widths)
