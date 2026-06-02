"""Utility functions for book generation and placement calculations.

This module provides helper functions for creating book objects, computing
placement poses, validating orientations, and managing book metadata for
scene generation workflows.
"""

import os
import random
from pathlib import Path
from typing import Final, Literal, Sequence

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

from espire.simulation.env.core.env import BaseEnv, get_current_env
from espire.simulation.env.core.object import SingleRigidObject, UsdObject
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.object.bookend import Bookend
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.book import (
    get_current_face_center,
    get_current_face_normal,
    xy_aabb_size_from_rot,
)
from espire.simulation.utils.geometry.spatial_transform import (
    axes_to_rotation,
)
from espire.simulation.utils.geometry.surface_placement import SupportSurfaceGrid
from espire.utils.logger import get_logger
from espire.utils.path import get_assets_path

try:
    from isaacsim.core.api.objects import FixedCylinder
    from omni.physx import acquire_physx_scene_query_interface
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e
    FixedCylinder = None
    acquire_physx_scene_query_interface = None

LOGGER = get_logger("SceneGeneration")


PlaceType = Literal["vertical", "horizontal", "tilting"]

BORDER_THRESHOLD: tuple[float, float] = (
    0.05,
    0.05,  # Minimum XY-plane distance to other books when checking collisions
)
BALL_RADIUS_MULTIPLIER: Final[float] = 0.5
DEFAULT_BALL_GAP: Final[float] = -0.01


PHYSX_QUERY_INTERFACE = (
    acquire_physx_scene_query_interface() if acquire_physx_scene_query_interface else None
)

SUPPORTER_HEIGHT_RATIO = 0.55
SUPPORTER_WIDTH_BORDER = 0.05
SUPPORTER_WIDTH_MIN = 0.03
SUPPORTER_LENGTH_LIMIT = 0.15
SUPPORTER_GAP = 3e-3

STABILITY_WINDOW = 6
STABILITY_MAX_FRAMES = 30
STABILITY_LIN_EPS = 0.02
STABILITY_ANG_EPS = 0.15
STABILITY_POS_EPS = 0.003
STABILITY_ROT_EPS = 0.05
STABILITY_BOUND_MULT = 2.5
STABILITY_TREND_MULT = 0.1

# ------------------------------
# Helper Functions
# ------------------------------
def make_book(
    index: int,
    cfg_path: str,
    size: dict,
    *,
    step_world: bool = True,
) -> Book:
    """Create and initialize a Book object from configuration.

    Loads a book configuration from a directory, creates a Book instance
    with specified dimensions, and initializes it for simulation.

    Args:
        index: Unique index for book naming
        cfg_path: Path to book configuration directory
        size: Dictionary with height, width, thickness in millimeters
        step_world: Whether to step the current env once after scaling (default True)

    Returns:
        Initialized Book object

    Note:
        Converts dimensions from millimeters to meters for simulation.
        Creates unique prim path based on index. The book is scaled
        to specified dimensions and fully initialized for physics.
    """
    usd_path, config = Book.load_config_from_directory(cfg_path)

    book = Book(
        name=f"book_{index}",
        prim_path=f"/World/Objects/book_{index}",
        usd_path=usd_path,
        config=config,
    )
    book.scale_to(size["height"], size["width"], size["thickness"])
    if step_world:
        # HACK, wait for synchronization
        env = get_current_env()
        if env is not None:
            env.world.step(render=False)

    book.initialize()
    return book


def get_book_place_pose(
    book: Book,
    facing_face: BookFace,
    up_face: BookFace,
    horizontal_rotation: float | None = None,  # deg
    vertical_rotation: float | None = None,  # deg, rotation around +Y (spine)
) -> tuple[list[float], tuple[float, float], float]:
    """Compute book placement pose with specified orientation constraints.

    Calculates the required orientation quaternion, XY footprint size, and
    vertical offset for placing a book with specific facing and upward faces.
    Supports optional horizontal and vertical rotation adjustments.

    Args:
        book: Book object to compute pose for
        facing_face: Face that should face forward (e.g., BookFace.SPINE)
        up_face: Face that should point upward (e.g., BookFace.TOP_EDGE)
        horizontal_rotation: Rotation around world Z axis in degrees (optional)
        vertical_rotation: Rotation around spine axis in degrees (optional)

    Returns:
        tuple of (orientation_quat, size_xy, dz) where:
        - orientation_quat: Orientation as [w, x, y, z] quaternion
        - size_xy: XY footprint dimensions as (width, depth)
        - dz: Vertical offset from placement surface

    Note:
        Computes base orientation to align specified faces, then applies
        vertical rotation around the spine axis, and finally horizontal
        rotation around the world Z axis. The vertical offset accounts
        for the book's oriented bounding box center height.
    """
    # 1) Basic alignment
    exp_forward = book._face_normals[facing_face.opposite]
    exp_up = book._face_normals[up_face]
    exp_left = np.cross(exp_up, exp_forward)

    src = np.column_stack([exp_forward, exp_left, exp_up])
    R_base = R.from_matrix(np.eye(3) @ np.linalg.inv(src))

    # 2) Vertical tilt: rotation around spine (+Y) axis
    R_after_vert = R_base
    if vertical_rotation is not None:
        axis_world = R_base.apply(np.array([0, 1, 0]))  # map local +Y to current world
        R_vert = R.from_rotvec(np.radians(vertical_rotation) * axis_world)
        R_after_vert = R_vert * R_base

    # 3) Calculate dz
    dz = book.get_obb().reoriented(R_after_vert).get_center_height_offset()

    # 4) size_xy (without yaw first)
    Rm_vert = R_after_vert
    size_xy_no_yaw = xy_aabb_size_from_rot(
        Rm_vert, book.height, book.width, book.thickness
    )

    # 5) Final yaw (world Z axis)
    if horizontal_rotation is not None:
        R_yaw = R.from_euler("Z", horizontal_rotation, degrees=True)
        R_final = R_yaw * R_after_vert
    else:
        R_final = R_after_vert

    orientation = R_final.as_quat(scalar_first=True).tolist()

    return orientation, size_xy_no_yaw, dz


def make_pose(
    book: Book, place_type: PlaceType, extra_length_for_bookend: float = 0
) -> tuple[tuple[float, float], float, list[float], float, float]:
    """Generate random placement pose for specified book placement type.

    Creates randomized placement parameters for different book orientations
    including vertical, horizontal, and tilted placements. Generates random
    rotations within appropriate ranges for each placement type.

    Args:
        book: Book object to generate pose for
        place_type: Type of placement ('vertical', 'horizontal', 'tilting')
        extra_length_for_bookend: Additional length for bookend consideration

    Returns:
        tuple of (size_xy, yaw_angle, orientation, dz, dx) where:
        - size_xy: XY footprint dimensions as (width, depth)
        - yaw_angle: Random yaw rotation angle in degrees (around world +Z)
        - orientation: Full orientation quaternion [w, x, y, z]
        - dz: Vertical offset from surface
        - dx: Horizontal offset for bookend placement (0 if not applicable)

    Note:
        Different placement types have different orientation constraints:
        - vertical: Spine vertical, top edge up, random yaw rotation
        - horizontal: Top edge down, front cover forward, random yaw rotation
        - tilting: Spine vertical, top edge up, random pitch (±10-30°) and yaw

        Returns appropriate horizontal offset for tilted placements that
        may need bookend supporters.
    """
    sign = None
    if place_type == "vertical":
        facing, up = BookFace.SPINE, BookFace.TOP_EDGE
        yaw_angle = random.uniform(0, 360)
        orientation, size_xy, dz = get_book_place_pose(
            book, facing, up, horizontal_rotation=yaw_angle
        )
    elif place_type == "horizontal":
        facing, up = BookFace.TOP_EDGE, BookFace.FRONT_COVER
        yaw_angle = random.uniform(0, 360)
        orientation, size_xy, dz = get_book_place_pose(
            book, facing, up, horizontal_rotation=yaw_angle
        )
    elif place_type == "tilting":
        facing, up = BookFace.SPINE, BookFace.TOP_EDGE
        sign = random.choice([-1, 1])
        pitch_angle = sign * random.uniform(10, 30)
        yaw_angle = random.uniform(0, 360)
        orientation, size_xy, dz = get_book_place_pose(
            book,
            facing,
            up,
            horizontal_rotation=yaw_angle,
            vertical_rotation=pitch_angle,
        )
    else:
        raise ValueError(f"Invalid place_type: {place_type}")

    dx = 0 if sign is None else sign * extra_length_for_bookend
    return size_xy, yaw_angle, orientation, dz, dx


def is_object_stable(
    env: BaseEnv,
    rigid_obj: SingleRigidObject,
) -> bool:
    """Check whether a rigid object settles within stability thresholds.

    Args:
        env: Simulation environment used for stepping and state queries.
        rigid_obj: Rigid object to evaluate.

    Returns:
        ``True`` when the object settles within the configured thresholds.
    """
    from collections import deque

    window = STABILITY_WINDOW
    max_frames = STABILITY_MAX_FRAMES
    lin_eps = STABILITY_LIN_EPS
    ang_eps = STABILITY_ANG_EPS
    pos_eps = STABILITY_POS_EPS
    rot_eps = STABILITY_ROT_EPS
    pos_bound = pos_eps * STABILITY_BOUND_MULT
    rot_bound = rot_eps * STABILITY_BOUND_MULT
    pos_trend_eps = pos_eps * STABILITY_TREND_MULT
    rot_trend_eps = rot_eps * STABILITY_TREND_MULT

    def mono_inc(vals: list[float], eps: float) -> bool:
        return all(vals[i] >= vals[i - 1] + eps for i in range(1, len(vals)))

    lin_hist: deque[float] = deque(maxlen=window)
    ang_hist: deque[float] = deque(maxlen=window)
    pos_hist: deque[np.ndarray] = deque(maxlen=window)
    ori_hist: deque[Sequence[float]] = deque(maxlen=window)

    for _ in range(max_frames):
        env.world.step(render=False)

        rigid_prim = rigid_obj.get_rigid_prim()
        v = np.linalg.norm(rigid_prim.get_linear_velocity())
        w = np.linalg.norm(rigid_prim.get_angular_velocity())
        pos, ori = rigid_prim.get_world_pose()

        lin_hist.append(v)
        ang_hist.append(w)
        pos_hist.append(np.array(pos))
        ori_hist.append(ori)

        if len(lin_hist) == window:
            avg_lin = sum(lin_hist) / window
            avg_ang = sum(ang_hist) / window
            vel_ok = avg_lin < lin_eps and avg_ang < ang_eps

            pos0 = pos_hist[0]
            r0 = R.from_quat(ori_hist[0], scalar_first=True)
            pos_delta = np.linalg.norm(pos_hist[-1] - pos0)
            rot_delta = (r0.inv() * R.from_quat(ori_hist[-1], scalar_first=True)).magnitude()
            pose_ok = pos_delta < pos_eps and rot_delta < rot_eps

            pos_deltas = [np.linalg.norm(p - pos0) for p in pos_hist]
            rot_deltas = [
                (r0.inv() * R.from_quat(o, scalar_first=True)).magnitude()
                for o in ori_hist
            ]
            pos_span = max(pos_deltas) - min(pos_deltas)
            rot_span = max(rot_deltas) - min(rot_deltas)
            trend_ok = (
                pos_span < pos_bound
                and rot_span < rot_bound
                and (not mono_inc(pos_deltas, pos_trend_eps))
                and (not mono_inc(rot_deltas, rot_trend_eps))
            )

            if vel_ok or pose_ok or trend_ok:
                return True  # stable enough

    return False  # not settled


def check_z_angle(
    q: Sequence[float],
    min_rad: float = np.deg2rad(10),
    max_rad: float = np.deg2rad(45),
) -> bool:
    """Check whether a quaternion stays within the z-angle window.

    Args:
        q: Quaternion in scalar-first order.
        min_rad: Minimum allowed angle in radians.
        max_rad: Maximum allowed angle in radians.

    Returns:
        True if the +X axis of the quaternion is inside the allowed angle range.
    """
    r = R.from_quat(q, scalar_first=True)
    x_dir = r.apply([1, 0, 0])
    z_axis = np.array([0.0, 0.0, 1.0])
    cos_angle = np.dot(x_dir, z_axis) / (np.linalg.norm(x_dir) * np.linalg.norm(z_axis))
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    return min_rad < angle < max_rad


def check_flat_angle(
    q: Sequence[float], min_rad: float = np.deg2rad(80)
) -> bool:
    """Check whether a quaternion is near horizontal.

    Args:
        q: Quaternion in scalar-first order.
        min_rad: Minimum horizontal angle threshold in radians.

    Returns:
        True if the local +X axis is close enough to horizontal.
    """
    r = R.from_quat(q, scalar_first=True)
    x_dir = r.apply([1.0, 0.0, 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])
    denom = np.linalg.norm(x_dir) * np.linalg.norm(z_axis)
    if denom < 1e-9:
        return False
    cos_angle = np.dot(x_dir, z_axis) / denom
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.arccos(abs(cos_angle))
    return angle >= min_rad


def on_table_check(env: StudyRoomEnv, book: Book, bookend: UsdObject | None) -> bool:
    """Check whether a book and optional bookend stay on the table.

    Args:
        env: Study-room environment containing the table.
        book: Book to validate.
        bookend: Optional supporter object to validate.

    Returns:
        True if every object stays within the table footprint.
    """
    x_mid, x_size = env.table.center_x, env.table.size_x
    y_mid, y_size = env.table.center_y, env.table.size_y
    x_min, x_max = (x_mid - x_size / 2, x_mid + x_size / 2)
    y_min, y_max = (y_mid - y_size / 2, y_mid + y_size / 2)

    def _in_boundary(x: UsdObject):
        corners = x.get_obb().get_corners()
        for p in corners:
            if p[0] < x_min or p[0] > x_max or p[1] < y_min or p[1] > y_max:
                return False
        return True

    result = _in_boundary(book)
    if bookend is not None:
        result = result and _in_boundary(bookend)

    return result


def are_quaternions_close(
    q1: Sequence[float], q2: Sequence[float], tol: float = 0.2, tol_z: float = 0.02
) -> bool:
    """Check whether two quaternions represent similar rotations.

    Args:
        q1: First quaternion in scalar-first order.
        q2: Second quaternion in scalar-first order.
        tol: Maximum rotation delta in radians.
        tol_z: Maximum world-z alignment delta in radians.

    Returns:
        True if both quaternions represent similar rotations.
    """
    r1 = R.from_quat(q1, scalar_first=True)
    r2 = R.from_quat(q2, scalar_first=True)
    relative_rot = r1.inv() * r2
    delta = relative_rot.magnitude()
    if delta >= tol:
        return False
    
    z_axis = np.array([0.0, 0.0, 1.0])
    z1 = r1.apply(z_axis)
    z2 = r2.apply(z_axis)
    cos_angle = np.clip(np.dot(z1, z2) / (np.linalg.norm(z1) * np.linalg.norm(z2)), -1.0, 1.0)
    angle_z = np.arccos(cos_angle)

    if angle_z >= tol_z:
        return False

    return True


def is_far_enough(
    candidate_pos: tuple[float, float, float],
    placed: dict,
    threshold: tuple[float, float] = BORDER_THRESHOLD,
) -> bool:
    """Check whether a candidate position clears existing books.

    Args:
        candidate_pos: Candidate world position.
        placed: Existing placed-book metadata.
        threshold: Minimum XY spacing thresholds.

    Returns:
        True if the candidate position is far enough from all placed books.
    """
    for info in placed.values():
        # It's ok to use translation because they are all referred by table
        px, py, _ = info["position"]
        if (
            abs(candidate_pos[0] - px) <= threshold[0]
            or abs(candidate_pos[1] - py) <= threshold[1]
        ):
            return False
    return True


def merge_and_save_book_cfg(raw_cfg: dict, output_file: Path, placed: dict) -> None:
    """Merge placed books configuration with input layout and save to file.

    Reads the original layout configuration file, adds the placed books data
    under a 'books' key, and saves the merged configuration to a new file.
    Sanitizes the placed books data to remove metadata fields before saving.

    Args:
        placed: Dictionary of placed books with placement metadata

    Note:
        Output files are saved to the provided output_file path.
        Only standard fields (directory, size, position, orientation) are preserved.
        Metadata fields (starting with '_') are removed during sanitization.
    """
    # Sanitize placed so that metadata keys (starting with '_') are removed
    sanitized = {}
    for book_name, info in placed.items():
        filtered = {
            "directory": info["directory"],
            "size": info["size"],
            "position": info["position"],
            "orientation": info["orientation"],
        }
        if "supporters" in info:
            filtered["supporters"] = info["supporters"]
        sanitized[book_name] = filtered

    raw_cfg["books"] = sanitized

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        yaml.dump(raw_cfg, f, sort_keys=False)


def estimate_supporter(
    book: Book,
    supporter_size: dict[str, float],
    height_ratio: float = SUPPORTER_HEIGHT_RATIO,
    width_border: float = SUPPORTER_WIDTH_BORDER,
    length_limit: float = SUPPORTER_LENGTH_LIMIT,
    gap: float = SUPPORTER_GAP,
):
    """Estimate supporter geometry for a tilted book.

    Args:
        book: Tilted book that needs support.
        supporter_size: Supporter size dictionary.
        height_ratio: Minimum supported height ratio.
        width_border: Minimum free width at both book sides.
        length_limit: Maximum allowed supporter length.
        gap: Extra gap between book and supporter.

    Returns:
        Support point, support rotation, and optional scale tuple.
    """
    need_scale = False
    supporter_length = supporter_size["Length"]
    l_scale = 1.0
    if supporter_length > length_limit:
        l_scale = length_limit / supporter_length
        need_scale = True

    supporter_width = supporter_size["Width"]
    w_scale = 1.0
    target_width = max(book.width - 2 * width_border, SUPPORTER_WIDTH_MIN)
    if supporter_width > target_width:
        w_scale = target_width / supporter_width
        need_scale = True

    # 1. Get which cover is at the bottom (sign for Z_b)
    front_center = get_current_face_center(book, BookFace.FRONT_COVER)
    back_center = get_current_face_center(book, BookFace.BACK_COVER)
    use_front = front_center[2] <= back_center[2]
    sign = 1.0 if use_front else -1.0

    # 2. Get the book pose in world
    book_pos, book_ori = book.get_world_pose()
    Rb = R.from_quat(book_ori, scalar_first=True)

    # 3. Compute the world position of the bottom edge center
    lower_edge_center_offset = np.array(
        [
            -book.height * 0.5,  # -X_b (bottom)
            0.0,  # Y_b (center)
            sign * book.thickness * 0.5,  # Z_b outward (choose cover side)
        ],
        dtype=float,
    )
    lower_edge_center = book_pos + Rb.apply(lower_edge_center_offset)

    # 4. Determine the book's top_edge (X_b) direction in world
    tilt_dir = Rb.apply([1.0, 0.0, 0.0])
    tilt_norm = np.linalg.norm(tilt_dir)
    if tilt_norm < 1e-6:
        raise ValueError("Book's top_edge direction is ill-defined (norm too small)")

    # 5. Compute vertical and horizontal components of the tilt direction
    vz = tilt_dir[2]
    vxy = np.linalg.norm(tilt_dir[:2])

    # Make sure book is not perfectly horizontal (no vertical support possible)
    if abs(vz) < 1e-6:
        raise ValueError(
            "Book is almost horizontal; cannot support with a vertical supporter"
        )

    # 6. Compute the vertical (Z) projection of book height
    #    This is the max possible supporter vertical height
    book_height_proj = (
        book.height * vz / tilt_norm
    )  # signed (could be negative if upside down)
    z_dir = Rb.apply([0.0, 0.0, 1.0])
    book_height_proj -= abs(z_dir[2]) * book.thickness * 0.5
    if book_height_proj <= 0:
        raise ValueError("Book's top_edge is not above its base; cannot support")

    h_scale = 1.0
    # 7. Enforce minimum height requirement
    min_support_height = book_height_proj * height_ratio
    supporter_height = supporter_size["Height"]
    if supporter_height < min_support_height:
        # Not tall enough, must upscale
        effective_height = min_support_height
        h_scale = effective_height / supporter_height
        need_scale = True
    elif supporter_height > book_height_proj:
        # Too tall, cap at max
        effective_height = book_height_proj
        h_scale = effective_height / supporter_height
        need_scale = True
    else:
        # Good, use as is
        effective_height = supporter_height

    # 8. Compute the required horizontal distance from book base to supporter contact
    #    Geometry: vertical / tan(theta) = horizontal, tan(theta) = vxy / |vz|
    tan_theta = vxy / abs(vz)
    distance = effective_height * tan_theta + gap

    # 9. Compute unit horizontal direction in the world XY plane (projected top_edge)
    hori_dir = tilt_dir.copy()
    hori_dir[2] = 0.0
    hori_norm = np.linalg.norm(hori_dir)
    if hori_norm < 1e-6:
        raise ValueError(
            "Book's top_edge is nearly vertical; horizontal support direction ill-defined"
        )
    hori_dir /= hori_norm

    # 10. Calculate final world position for the supporter's anchor
    support_contact = lower_edge_center + distance * hori_dir
    support_point = support_contact
    support_rot = axes_to_rotation(hori_dir, np.array([0.0, 0.0, 1.0]))

    # 11. Final sanity checks (e.g. is the supporter within plausible range)
    if not np.isfinite(support_point).all():
        raise ValueError(
            "Computed support point is not finite (NaN or inf). Check geometry."
        )

    if need_scale:
        return support_point, support_rot, (l_scale, w_scale, h_scale)
    return support_point, support_rot, None


def has_spine_clearance(
    pos_world: np.ndarray,
    orientation: list[float],  # [w, x, y, z], scalar_first=True
    spine_local: np.ndarray,
    clearance: float = 0.16,
    up_offset: float = 0.04,
    ball_gap: float = DEFAULT_BALL_GAP,
    ignore_prims: set[str] | None = None,
) -> bool:
    """Check if book spine has sufficient clearance from other objects.

    Tests for clear space in front of a book's spine to ensure accessibility
    and prevent collisions. Uses multiple sphere collision checks along the
    spine direction to verify clearance.

    Args:
        pos_world: Book position in world coordinates
        orientation: Book orientation as quaternion [w, x, y, z]
        spine_local: Spine direction vector in book-local coordinates
        clearance: Required clearance distance in meters (default: 0.16m)
        up_offset: Vertical offset for sphere placement (default: 0.04m)
        ball_gap: Gap adjustment for sphere positioning (default: -0.01m)
        ignore_prims: Set of primitive paths to ignore during collision checks

    Returns:
        True if spine has sufficient clearance, False otherwise

    Note:
        Places three test spheres along the spine direction at different
        lateral offsets to ensure comprehensive clearance checking. Uses PhysX
        overlap queries for efficient collision detection. Can ignore specific
        primitives (like the book itself) during collision checks.
    """
    if PHYSX_QUERY_INTERFACE is None:
        raise RuntimeError("PhysX scene query interface is not available.")

    rot = R.from_quat(orientation, scalar_first=True)
    spine_dir_world = rot.apply(spine_local)
    spine_dir_world /= np.linalg.norm(spine_dir_world)
    ball_radius = clearance * BALL_RADIUS_MULTIPLIER

    offsets_y = [-ball_radius, 0.0, ball_radius]

    for d_local_y in offsets_y:
        # Offset in spine local Y_b direction
        offset_local = np.array([0.0, d_local_y, up_offset], dtype=float)
        origin = pos_world + rot.apply(offset_local)
        center = origin + spine_dir_world * clearance / 2 + ball_gap

        if not ignore_prims:
            # Directly return False if any sphere collides with any object
            if PHYSX_QUERY_INTERFACE.overlap_sphere_any(ball_radius, center.tolist()):
                return False
        else:
            hit_valid = False

            def _cb(hit):
                nonlocal hit_valid
                if (getattr(hit, "collision", None) in ignore_prims) or (
                    getattr(hit, "rigid_body", None) in ignore_prims
                ):
                    return True  # continue
                hit_valid = True
                return False  # stop

            PHYSX_QUERY_INTERFACE.overlap_sphere(ball_radius, center.tolist(), _cb)
            if hit_valid:
                return False

    return True  # All spheres have no collisions


def make_placeholder(
    book: Book,
    parent: str = "/tmp",
    clearance: float = 0.16,
    ball_gap: float = DEFAULT_BALL_GAP,
):
    """Create a placeholder cylinder for book spine clearance visualization.

    Creates a physical cylinder placeholder in the simulation scene to visualize
    and reserve the clearance space required for a book's spine. This helps
    prevent other objects from being placed too close to the book spine.

    Args:
        book: Book object to create placeholder for
        parent: Parent prim path for placeholder (default: "/tmp")
        clearance: Clearance distance from spine (default: 0.16m)
        ball_gap: Gap adjustment for positioning (default: -0.01m)

    Note:
        The placeholder is created as a FixedCylinder with dimensions matching
        the clearance requirements. It persists in the scene to maintain spatial
        reservation for the book's accessibility space.
    """
    spine_dir_world = get_current_face_normal(book, BookFace.SPINE)
    origin = get_current_face_center(book, BookFace.SPINE)
    center = origin + spine_dir_world * clearance / 2 + ball_gap
    ball_radius = clearance * BALL_RADIUS_MULTIPLIER

    if FixedCylinder is None:
        raise RuntimeError("FixedCylinder is not available without Isaac Sim.")
    FixedCylinder(
        prim_path=f"{parent}/placeholder_{book.name}",
        name="placeholder_" + book.name,
        position=center,
        orientation=book.get_world_pose()[1],
        radius=ball_radius,
        height=clearance,
    )


TO_BORDER_THRESHOLD = 0.5
SMALL_VALUE_THRESHOLD = 1e-9
ANGLE_STEP_DEGREES = 45.0
ORIENTATION_ATTEMPTS = 8


def fix_book_pose_orientation(
    orientation: list[float],
    spine_local: np.ndarray,
    pos_world: np.ndarray,
    ranges: tuple[float, float, float, float],  # (min_x, min_y, max_x, max_y)
    *,
    thresh: float = TO_BORDER_THRESHOLD,
    scalar_first: bool = True,
) -> tuple[list[float], float]:
    """Rotate by 45° steps until forward spine is within threshold to boundary (XY only)."""
    min_x, min_y, max_x, max_y = ranges
    px, py = float(pos_world[0]), float(pos_world[1])
    EPS = SMALL_VALUE_THRESHOLD

    def dist_forward(dx: float, dy: float) -> float:
        t = []
        if abs(dx) > EPS:
            t.append(((max_x if dx > 0 else min_x) - px) / dx)
        if abs(dy) > EPS:
            t.append(((max_y if dy > 0 else min_y) - py) / dy)
        t = [v for v in t if v >= 0]
        return min(t) if t else float("inf")

    base = R.from_quat(orientation, scalar_first=scalar_first)
    for k in range(ORIENTATION_ATTEMPTS):
        ang = k * ANGLE_STEP_DEGREES
        rot = R.from_euler("Z", ang, degrees=True) * base
        d = rot.apply(spine_local)[:2]
        n = np.linalg.norm(d)
        if n < EPS:
            continue
        d /= n
        if dist_forward(d[0], d[1]) <= thresh:
            return rot.as_quat(scalar_first=scalar_first).tolist(), float(ang)

    raise RuntimeError("No valid orientation within forward boundary threshold.")


def get_bookend_info_list():
    """Discover available bookend configurations from assets directory.

    Scans the assets/bookends directory for bookend configurations.
    Looks for numbered directories containing info.yml configuration files.

    Returns:
        list of bookend directory paths that contain valid configurations

    Note:
        Bookend directories should be named with numbers (e.g., '1', '2')
        and contain an info.yml file with configuration data including
        bookend dimensions and properties.
    """
    bookends_path = get_assets_path() / "bookends"

    bookends = []
    for item in bookends_path.iterdir():
        if (
            item.is_dir() and item.name.isdigit()
        ):  # skip non-numerical special directories
            info_file = item / "info.yml"
            if info_file.exists():
                bookends.append(item)
    return bookends


_bookends = get_bookend_info_list()


class BookendUtil:
    """Static utility class for generate gadgets as bookends and place them.

    Provides methods to validate placement, creation,
    and select random bookend configurations from available assets.
    """

    @staticmethod
    def check_validness(
        config,
        pos,
        rot,
        scale,
        surface: SupportSurfaceGrid,
        pose_anchor: str = "base_center",
    ) -> tuple[bool, np.ndarray]:
        """Check if bookend gadget placement is valid within surface boundaries.

        Validates that a bookend gadget with given configuration, position, rotation,
        and scale fits within the specified surface boundaries.

        Args:
            config: Bookend configuration dictionary with Size information
            pos: Bookend position as [x, y, z]
            rot: Bookend rotation as Rotation object
            scale: Scale factor tuple (l_scale, w_scale, h_scale) for bookend dimensions,
             or None for no scaling (equivalent to (1.0, 1.0, 1.0))
            surface: Surface grid to validate against
            pose_anchor: Anchor convention for the bookend pose

        Returns:
            tuple of (is_valid, corner_points) where:
            - is_valid: True if bookend fits within surface boundaries
            - corner_points: list of bookend corner positions for debugging

        Note:
            Checks all four corners of the bookend's rectangular footprint
            against the surface boundaries. Applies scaling to dimensions
            before validation. Uses small epsilon tolerance for boundary checks.
        """
        # Just check if the bookend is within the surface bounds,
        # empty space should be ensured by before placing the bookend.
        size_config = config["Bookend"]["Size"]
        if scale is None:
            scale = (1.0, 1.0, 1.0)
        L = size_config["Length"] * scale[0]
        W = size_config["Width"] * scale[1]

        min_x, max_x = sorted([surface.start_x, surface.end_x])
        min_y, max_y = sorted([surface.start_y, surface.end_y])

        Rm = rot.as_matrix()
        x_axis_xy = Rm[:2, 0] / np.linalg.norm(Rm[:2, 0])
        y_axis_xy = Rm[:2, 1] / np.linalg.norm(Rm[:2, 1])

        p = np.array(pos[:2], dtype=float)
        if pose_anchor == "support_face":
            # TODO: unify all bookend assets to base_center anchor.
            p = p + 0.5 * L * x_axis_xy

        hx, hy = 0.5 * L, 0.5 * W
        corners = np.vstack(
            [
                p + hx * x_axis_xy + hy * y_axis_xy,
                p + hx * x_axis_xy - hy * y_axis_xy,
                p - hx * x_axis_xy + hy * y_axis_xy,
                p - hx * x_axis_xy - hy * y_axis_xy,
            ]
        )

        eps = 1e-9
        inside = (
            (corners[:, 0] >= min_x - eps)
            & (corners[:, 0] <= max_x + eps)
            & (corners[:, 1] >= min_y - eps)
            & (corners[:, 1] <= max_y + eps)
        )

        return inside.all(), corners

    @staticmethod
    def set_in_scene(
        book_name: str,
        pos: list[float],
        rot: R,
        scale: tuple[float, float, float] | None,
        usd_path: str,
        config: dict,
        directory: str | Path,
        veritical_offset: float = 0.02,
        pose_anchor: str = "base_center",
    ):
        """Create and place the USD gadget in the simulation scene.

        Instantiates it from USD asset, applies scaling if needed,
        positions it in the world, and initializes it for physics simulation.

        Args:
            book_name: Name of the book being supported (used for bookend naming)
            pos: World position [x, y, z] for bookend placement
            rot: Rotation as scipy Rotation object
            scale: Scale factor tuple (l_scale, w_scale, h_scale) for bookend dimensions,
             or None for original size (equivalent to (1.0, 1.0, 1.0))
            usd_path: Path to bookend USD asset file
            config: Bookend configuration dictionary
            directory: Directory containing the bookend info.yml
            veritical_offset: Vertical offset from computed position (default: 0.03m)
            pose_anchor: Anchor convention for the bookend pose

        Returns:
            tuple of (bookend_object, supporter_config) where:
            - bookend_object: Initialized Bookend instance
            - supporter_config: Dictionary with bookend placement data

        Note:
            Creates a unique bookend name based on the supported book name.
            Applies scaling to length, width, and height dimensions if specified.
            Performs simulation synchronization steps to ensure proper initialization.
            Returns configuration data for saving placement information.
        """
        size_config = config["Bookend"]["Size"]
        if scale is not None:
            x = size_config["Length"] * scale[0]
            y = size_config["Width"] * scale[1]
            z = size_config["Height"] * scale[2]
        else:
            x = size_config["Length"]
            y = size_config["Width"]
            z = size_config["Height"]
        bookend_name = f"{book_name}_bookend"
        bookend_prim_path = f"/World/Objects/{bookend_name}"
        bookend = Bookend(
            bookend_name,
            bookend_prim_path,
            usd_path,
            (x, y, z),
            config,
            pose_anchor=pose_anchor,
        )
        if scale is not None:
            bookend.scale_to(x, y, z)
        ori = rot.as_quat(scalar_first=True)
        pos[2] += veritical_offset  # Adjust vertical position

        bookend.initialize()
        bookend.prim.set_world_pose(pos, ori)

        return bookend, {
            "name": bookend_name,
            "directory": Path(directory).relative_to(get_assets_path()).as_posix(),
            "position": bookend.prim.get_world_pose()[0].tolist(),
            "orientation": bookend.prim.get_world_pose()[1].tolist(),
            "size": [float(x), float(y), float(z)],
        }

    @staticmethod
    def get_a_tilted():
        """Select a random bookend configuration from available assets.

        Randomly chooses from discovered bookend configurations and returns
        the USD path and configuration data for the selected bookend.

        Returns:
            tuple of (directory, usd_path, config) where:
            - directory: Directory containing the selected bookend info.yml
            - usd_path: Path to the selected bookend USD asset
            - config: Configuration dictionary for the bookend

        Note:
            Uses the global list of discovered bookends maintained in the module.
            Selection is uniform random from all available bookend configurations.
            This allows for variety in bookend appearance and dimensions.
        """
        path = random.choice(_bookends)
        usd_path, config = UsdObject.load_config_from_directory(path)
        return path.as_posix(), usd_path, config

    @staticmethod
    def get_a_flat():
        """Return the dedicated flat bookend asset and config."""
        # MUST USE THIS ONE
        flat_bookend_path = get_assets_path() / "bookends" / "flat"
        usd_path, config = UsdObject.load_config_from_directory(flat_bookend_path)
        return flat_bookend_path.as_posix(), usd_path, config
