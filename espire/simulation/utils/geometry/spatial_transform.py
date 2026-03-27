"""Spatial transformation and geometry calculation utilities for the ESR simulation framework.

This module provides utilities for:
- 3D spatial transformations and coordinate system conversions
- Distance calculations between geometric primitives
- Rotation and orientation operations
- Collision detection and spatial relationship analysis

All functions support efficient 3D geometric operations for simulation planning.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np
from distance3d.distance import (
    line_to_box,
    line_segment_to_box,
    point_to_box,
    point_to_line_segment,
)
from distance3d.colliders import Box
from distance3d.gjk import gjk_distance
from scipy.spatial.transform import Rotation as R


try:
    from isaacsim.core.utils import transformations as tf_utils
    from isaacsim.core.utils.bounds import get_obb_corners
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


def rot_degrees_to_orientation(rotation):
    """Convert rotation in degrees to quaternion orientation.

    Args:
        rotation: Rotation angles in degrees as [rx, ry, rz]

    Returns:
        Quaternion as list [x, y, z, w]
    """
    r = R.from_euler("XYZ", rotation, degrees=True)
    q = r.as_quat(scalar_first=True)
    return q.tolist()


def quaternion_delta_to_rotation(q_initial, q_current) -> R:
    """Calculate relative rotation between two quaternions.

    Args:
        q_initial: Initial quaternion
        q_current: Current quaternion

    Returns:
        Rotation object representing the relative rotation
    """
    r_initial = R.from_quat(q_initial, scalar_first=True)
    r_current = R.from_quat(q_current, scalar_first=True)

    r_relative = r_current * r_initial.inv()

    return r_relative


def axes_to_matrix(forward: np.ndarray, up: np.ndarray):
    """
    Construct a rotation matrix given a forward and up vector.

    Args:
        forward (ndarray): 3-element array representing the forward direction.
        up (ndarray): 3-element array representing the up direction.

    Returns:
        ndarray: a 3x3 rotation matrix.
    """
    assert abs(np.dot(forward, up)) < 1e-3

    left = np.cross(up, forward)
    left = left / np.linalg.norm(left)
    rot_mat = np.column_stack([forward, left, up])

    return rot_mat


def axes_to_rotation(forward: np.ndarray, up: np.ndarray) -> R:
    """
    Construct a rotation object as axes of the coordinate system.

    Args:
        forward (ndarray): 3-element array representing the forward direction.
        up (ndarray): 3-element array representing the up direction.

    Returns:
        Rotation: a rotation object.
    """
    return R.from_matrix(axes_to_matrix(forward, up))


def axes_to_axes(
    forward0: np.ndarray, up0: np.ndarray, forward1: np.ndarray, up1: np.ndarray
) -> R:
    """Return rotation that maps axes (forward0, up0) into (forward1, up1)."""
    rot0 = axes_to_rotation(forward0, up0)
    rot1 = axes_to_rotation(forward1, up1)
    return rot1 * rot0.inv()


def to_axes(
    position: np.ndarray | None = None,
    orientation: R | np.ndarray | None = None,
    *,
    axes_origin: np.ndarray,
    axes_rotation: R | np.ndarray,
) -> tuple[np.ndarray | None, R | np.ndarray | None]:
    """
    Convert position/orientation from world frame to given axes frame.

    Args:
        position: (3,) position in world frame (None if not needed).
        orientation: Rotation in world frame (None if not needed).
        axes_origin: (3,) origin of the axes in world coordinates.
        axes_rotation: Rotation (local->world) of the axes. Supports
            scipy Rotation, 3x3 rotation matrix, or quaternion (wxyz).

    Returns:
        (position_axes, orientation_axes):
        position and orientation expressed in the axes frame.
    """
    if not isinstance(axes_rotation, R):
        axes_rotation = np.asarray(axes_rotation)
        if axes_rotation.shape == (3, 3):
            axes_rotation = R.from_matrix(axes_rotation)
        elif axes_rotation.shape == (4,):
            axes_rotation = R.from_quat(axes_rotation, scalar_first=True)
        else:
            raise ValueError(
                "axes_rotation must be Rotation, 3x3 matrix, or quaternion (wxyz)."
            )

    inv = axes_rotation.inv()

    pos_axes = None
    if position is not None:
        pos_axes = inv.apply(position - axes_origin)

    ori_axes = None
    if orientation is not None:
        if isinstance(orientation, np.ndarray):
            rotation = R.from_quat(orientation, scalar_first=True)
        else:
            rotation = orientation
        ori_axes = inv * rotation
        if isinstance(orientation, np.ndarray):
            ori_axes = ori_axes.as_quat(scalar_first=True)

    return pos_axes, ori_axes


def from_axes_to_world(
    position: np.ndarray | None,
    orientation: np.ndarray | None = None,  # wxyz
    *,
    axes_origin: np.ndarray,
    axes_rotation: R,  # local->world
) -> tuple[np.ndarray | None, np.ndarray | None]:  # <- 返回改为 ndarray | None
    """
    Convert position/orientation from given axes frame back to world frame.

    Args:
        position: (3,) position in axes frame (None if not needed).
        orientation: (4,) quaternion in axes frame, wxyz order (None if not needed).
        axes_origin: (3,) origin of the axes in world coordinates.
        axes_rotation: Rotation (local->world) of the axes.

    Returns:
        (position_world, orientation_world):
        position and quaternion (wxyz) in the world frame.
    """
    pos_world = None
    if position is not None:
        position = np.asarray(position, dtype=float)
        if position.shape != (3,):
            raise ValueError("position must have shape (3,).")
        pos_world = axes_rotation.apply(position) + axes_origin

    ori_world = None
    if orientation is not None:
        q = np.asarray(orientation, dtype=float)
        if q.shape != (4,):
            raise ValueError("orientation must have shape (4,) as wxyz.")
        rot_local = R.from_quat(q, scalar_first=True)  # wxyz -> Rotation
        rot_world = axes_rotation * rot_local  # local->world
        ori_world = rot_world.as_quat(scalar_first=True)  # Rotation -> wxyz

    return pos_world, ori_world


def pose_to_matrix(position: np.ndarray, orientation: np.ndarray) -> np.ndarray:
    """Convert (position, quaternion) to 4x4 transformation matrix.

    Args:
        position: 3D position as numpy array
        orientation: Quaternion as numpy array [x, y, z, w]

    Returns:
        4x4 transformation matrix as numpy array
    """
    return tf_utils.tf_matrix_from_pose(position, orientation)


def matrix_to_pose(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert 4x4 transformation matrix to (position, quaternion).

    Args:
        matrix: 4x4 transformation matrix

    Returns:
        tuple of (position, quaternion) as numpy arrays
    """
    return tf_utils.pose_from_tf_matrix(matrix)


def get_relative_pose(target_prim, reference_prim):
    """Get target_prim pose relative to reference_prim.

    Args:
        target_prim: Target primitive object
        reference_prim: Reference primitive object

    Returns:
        tuple of (relative_position, relative_orientation)
    """
    # world pose
    target_pos, target_rot = target_prim.get_world_pose()
    ref_pos, ref_rot = reference_prim.get_world_pose()

    # world -> matrix
    target_mat = pose_to_matrix(target_pos, target_rot)
    ref_mat = pose_to_matrix(ref_pos, ref_rot)

    # matrix operations
    ref_inv = np.linalg.inv(ref_mat)
    rel_mat = ref_inv @ target_mat

    # matrix -> pose
    return matrix_to_pose(rel_mat)


def get_world_pose_from_relative(relative_pose, reference_prim):
    """Convert relative pose to world pose.

    Args:
        relative_pose: tuple of (relative_position, relative_orientation)
        reference_prim: Reference primitive object

    Returns:
        tuple of (world_position, world_orientation)
    """
    rel_pos, rel_rot = relative_pose
    rel_mat = pose_to_matrix(rel_pos, rel_rot)

    ref_pos, ref_rot = reference_prim.get_world_pose()
    ref_mat = pose_to_matrix(ref_pos, ref_rot)

    world_mat = ref_mat @ rel_mat
    return matrix_to_pose(world_mat)


def yaw_to_quat(yaw):
    """Convert yaw angle to quaternion rotation around Z axis.

    Args:
        yaw: Yaw angle in radians

    Returns:
        Quaternion as numpy array [x, y, z, w]
    """
    q_new = R.from_euler("z", yaw) * R.from_quat([1, 0, 0, 0], scalar_first=True)
    return q_new.as_quat(scalar_first=True)


class OrientedBBox(NamedTuple):
    """An oriented bounding box with center, rotation axes, and half-extents.

    Attributes:
        center: 3D center position of the bounding box
        axes: Scipy Rotation object representing orientation
        half_extent: Half-sizes along each axis (x, y, z)
    """

    center: np.ndarray  # (3,)
    axes: R  # scipy Rotation
    half_extent: tuple[float, float, float]

    def as_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert to numpy arrays for center, axes, and half_extent.

        Returns:
            A tuple containing:
            - center: 3D center position as numpy array
            - axes: 3x3 rotation matrix as numpy array
            - half_extent: Half-extents as numpy array
        """
        return (
            self.center,
            self.axes.as_matrix().astype(np.float64),
            np.array(self.half_extent, dtype=np.float64),
        )

    def get_center_height_offset(self) -> float:
        """Compute the vertical (world‑Z) distance from the box center down to its lowest point.

        Returns:
            The vertical distance from center to bottom of the bounding box
        """
        # World Z unit vector
        z_axis = np.array([0.0, 0.0, 1.0])

        # Rotation matrix: local basis → world basis
        rot_mat = self.axes.as_matrix()  # shape (3,3)
        # Each column rot_mat[:, i] is the world‑frame direction of local axis i

        w = rot_mat.T @ z_axis  # shape (3,)

        # Half‑extents along local x, y, z
        h = np.array(self.half_extent)

        # Height offset = sum_i |projection_i| * half_extent_i
        return float(np.dot(np.abs(w), h))

    def get_center_foward_offset(self) -> float:
        """Compute the forward (world‑X) distance from the box center to its front face.

        Returns:
            The forward distance from center to front of the bounding box
        """
        # World X unit vector
        x_axis = np.array([1.0, 0.0, 0.0])

        # Rotation matrix: local basis → world basis
        rot_mat = self.axes.as_matrix()  # shape (3,3)
        # Each column rot_mat[:, i] is the world‑frame direction of local axis i

        w = rot_mat.T @ x_axis  # shape (3,)

        # Half‑extents along local x, y, z
        h = np.array(self.half_extent)

        # Height offset = sum_i |projection_i| * half_extent_i
        return float(np.dot(np.abs(w), h))

    def rotated(self, delta: R) -> "OrientedBBox":
        """Apply a relative rotation to the bounding box.

        Args:
            delta: Relative rotation to apply

        Returns:
            New OrientedBBox with applied rotation
        """
        return OrientedBBox(self.center, delta * self.axes, self.half_extent)

    def reoriented(self, rotation: R) -> "OrientedBBox":
        """Set absolute orientation of the bounding box.

        Args:
            rotation: New rotation to set

        Returns:
            New OrientedBBox with specified orientation
        """
        return OrientedBBox(self.center, rotation, self.half_extent)

    def get_corners(self) -> np.ndarray:
        """Get the 8 corner points of the bounding box.

        Returns:
            Array of 8 corner points, each with 3 coordinates
        """
        return get_obb_corners(*self.as_numpy())


def point_to_obb(
    obb: OrientedBBox,
    point: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[bool, float]:
    """Check if a point is inside an oriented bounding box.

    Args:
        obb: Oriented bounding box to check against
        point: 3D point to check
        eps: Tolerance for distance check

    Returns:
        tuple of (is_inside, distance) where is_inside is True if point is within eps distance
    """
    # 1) distance3d needs full size (extents) and 4×4 pose
    DTYPE = np.float64

    point = np.asarray(point, dtype=DTYPE)
    size = np.asarray(obb.half_extent, dtype=DTYPE) * 2
    T = np.eye(4, dtype=DTYPE)
    T[:3, :3] = obb.axes.as_matrix().astype(DTYPE)
    T[:3, 3] = obb.center.astype(DTYPE)

    dist, _ = point_to_box(point, T, size)  # :contentReference[oaicite:1]{index=1}
    return bool(dist <= eps), float(dist)


def point_to_segment(
    point: np.ndarray,
    seg_start: np.ndarray,
    seg_end: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[bool, float]:
    """Check if a point is within tolerance distance of a line segment.

    Args:
        point: 3D point to check
        seg_start: Start point of line segment
        seg_end: End point of line segment
        eps: Tolerance distance for check

    Returns:
        tuple of (is_near, distance) where is_near is True if within eps distance
    """
    DTYPE = np.float64
    point = np.asarray(point, dtype=DTYPE)
    seg_start = np.asarray(seg_start, dtype=DTYPE)
    seg_end = np.asarray(seg_end, dtype=DTYPE)

    dist, _ = point_to_line_segment(point, seg_start, seg_end)
    return bool(dist <= eps), float(dist)


def segment_to_obb(
    seg_start: np.ndarray,
    seg_end: np.ndarray,
    obb: OrientedBBox,
    *,
    eps: float = 1e-6,
) -> tuple[bool, float]:
    """Check if a line segment intersects with an OBB.

    Args:
        seg_start: Start point of line segment
        seg_end: End point of line segment
        obb: Oriented bounding box to check against
        eps: Tolerance distance for check

    Returns:
        tuple of (is_intersecting, distance) where is_intersecting is True if within eps distance
    """
    DTYPE = np.float64
    seg_start = np.asarray(seg_start, dtype=DTYPE)
    seg_end = np.asarray(seg_end, dtype=DTYPE)

    size = np.asarray(obb.half_extent, dtype=DTYPE) * 2
    T = np.eye(4, dtype=DTYPE)
    T[:3, :3] = obb.axes.as_matrix().astype(DTYPE)
    T[:3, 3] = obb.center.astype(DTYPE)

    dist, _ = line_segment_to_box(seg_start, seg_end, T, size)
    return bool(dist <= eps), float(dist)


def line_to_obb(
    line_point: np.ndarray,
    line_dir: np.ndarray,
    obb: OrientedBBox,
    *,
    eps: float = 1e-6,
) -> tuple[bool, float]:
    """Check if a line segment intersects with an OBB.

    Args:
        seg_start: Start point of line segment
        seg_end: End point of line segment
        obb: Oriented bounding box to check against
        eps: Tolerance distance for check

    Returns:
        tuple of (is_intersecting, distance) where is_intersecting is True if within eps distance
    """
    DTYPE = np.float64
    line_point = np.asarray(line_point, dtype=DTYPE)
    line_dir = np.asarray(line_dir, dtype=DTYPE)

    size = np.asarray(obb.half_extent, dtype=DTYPE) * 2
    T = np.eye(4, dtype=DTYPE)
    T[:3, :3] = obb.axes.as_matrix().astype(DTYPE)
    T[:3, 3] = obb.center.astype(DTYPE)

    dist, _, _ = line_to_box(line_point, line_dir, T, size)
    return bool(dist <= eps), float(dist)


def obb_to_obb(
    obb_a: OrientedBBox,
    obb_b: OrientedBBox,
    *,
    eps: float = 1e-6,
    tolerance: float = 1e-10,
    max_distance_squared: float = 1e5,
    sanity_check: float = 1e-8,
) -> tuple[bool, float]:
    """Intersect-with-tolerance + minimum distance between two OBBs via GJK.

    Args:
        obb_a, obb_b: Oriented bounding boxes (with .center, .axes (Rotation), .half_extent).
        eps: Distance tolerance to treat as intersecting.
        tolerance: GJK termination tolerance.
        max_distance_squared: Early-out bound for GJK (squared).
        sanity_check: Small epsilon used interally by GJK for robustness.

    Returns:
        (is_intersecting, distance), where distance is the min Euclidean distance
        (0 if overlapping within numerical precision).
    """

    def _obb_to_box_collider(obb) -> Box:
        DTYPE = np.float64
        size = (np.asarray(obb.half_extent, dtype=DTYPE) * 2.0).astype(DTYPE)
        T = np.eye(4, dtype=DTYPE)
        T[:3, :3] = obb.axes.as_matrix().astype(DTYPE)  # rotation matrix
        T[:3, 3] = np.asarray(obb.center, dtype=DTYPE)  # translation
        return Box(T, size)

    box_a = _obb_to_box_collider(obb_a)
    box_b = _obb_to_box_collider(obb_b)

    dist, _, _, _ = gjk_distance(
        box_a,
        box_b,
        tolerance=tolerance,
        max_distance_squared=max_distance_squared,
        sanity_check=sanity_check,
    )
    return bool(dist <= eps), float(dist)


def obb_encounter_obb(
    obb_s: OrientedBBox,
    obb_l: OrientedBBox,
    *,
    eps: float = 1e-6,
) -> tuple[bool, float]:
    """Check if any corner of obb_s lies inside/on obb_l."""
    corners = obb_s.get_corners()
    cnt = 0
    for corner in corners:
        dist, _ = point_to_obb(obb_l, corner)
        if dist <= eps:
            cnt += 1

    return cnt > 0, cnt


def obb_can_place_by_drop(
    obb: OrientedBBox,
    place_pt: np.ndarray,  # Expected placement point (x, y, z)
    delta_h: float,  # Allowed distance to lift in +Z direction
    eps: float = 1e-6,  # Numerical tolerance, adjustable as needed
) -> tuple[bool, float]:
    """
    Shoot a probe segment of length delta_h along +Z and test contact with the OBB.

    Returns True if the segment intersects (distance==0), otherwise False.
    """
    # 1) Line segment start and end points
    seg_start = np.asarray(place_pt, dtype=float)
    seg_end = seg_start + np.array([0.0, 0.0, delta_h], dtype=float)

    # 2) Box parameters required by distance3d
    size = np.asarray(obb.half_extent, dtype=float) * 2.0  # full extents
    T = np.eye(4)  # 4×4 pose
    T[:3, :3] = obb.axes.as_matrix()
    T[:3, 3] = obb.center

    # 3) Calculate line segment-box distance
    dist, *_ = line_segment_to_box(
        seg_start, seg_end, T, size
    )  # :contentReference[oaicite:1]{index=1}

    # 4) Distance > 0 ⇒ No contact; Distance≈0 ⇒ Contact
    return dist <= eps, dist


def obb_can_fit_without_rotation(
    inner: OrientedBBox,
    outer: OrientedBBox,
    tol: float = 1e-8,
):
    """Return True if inner OBB can fit inside outer OBB without changing orientation."""
    outer_axes = outer.axes.as_matrix()  # shape: (3, 3)
    outer_half_lengths = np.asarray(outer.half_extent)  # shape: (3,)
    inner_axes = inner.axes.as_matrix()  # shape: (3, 3)
    inner_half_lengths = np.asarray(inner.half_extent)  # shape: (3,)

    # Project onto each outer box axis
    for i in range(3):
        u = outer_axes[:, i]  # Outer box axis i
        # Half projection length of inner box in u direction = Σ_j (inner_half[j] * |u·v_j|)
        proj = np.sum(
            inner_half_lengths * np.abs(inner_axes.T @ u)
        )  # (3,)·(3,) → scalar
        if proj - outer_half_lengths[i] > tol:
            return False
    return True


# Backward-compatible aliases during naming migration.
get_rot_mat = axes_to_matrix
get_axes_rotation = axes_to_rotation
