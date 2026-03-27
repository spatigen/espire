"""Face- and pose-aware placement planning for grasped books."""

from typing import Literal, Sequence
import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.app.task.semantic.constraints import (
    canonicalize_place_pose_constraint,
    match_place_pose_constraint,
    parse_place_angle_constraint,
    place_pose_error_deg,
)
from espire.simulation.env.core.robot import Manipulator
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.book import get_current_face_normal
from espire.simulation.utils.geometry.spatial_transform import (
    OrientedBBox,
    point_to_obb,
)
from espire.utils.logger import get_logger

LOGGER = get_logger(__name__)

PlaceConstraint = Literal["vertical", "horizontal", "tilted", "tilt", "any"]


class PlaceSolver:
    """Face- and pose-aware place planner (complementary to GraspSolver)."""

    _MAX_POS_CHANGE: float = 0.05  # max linear offset inward (m)
    _SAMPLE_STEPS: int = 10
    _MAX_ROLL_JITTER_DEG: float = 15.0
    _AUTO_ROLL_SAMPLE_TRIES: int = 64
    _ENABLE_PLACE_POSE_AUTO_ROLL: bool = True
    _ENABLE_PLACE_POSE_RUNTIME_CHECKS: bool = True

    def __init__(self, env: StudyRoomEnv):
        """Initialize with environment, robot, and currently grasped book."""
        assert env.robot is not None
        self._env: StudyRoomEnv = env
        self._robot: Manipulator = env.robot
        self._place_target: ShelfSpace | None = None
        self._pose_constraint: PlaceConstraint = "any"
        self._held_book: Book | None = self._env.get_grasped_object()
        checker = getattr(self._env, "is_place_pose_task", None)
        self._place_pose_template_enabled = bool(checker() if callable(checker) else False)

    # ------------------------ helpers ------------------------

    @staticmethod
    def _angle_to_world_z(book: Book) -> float:
        normal = get_current_face_normal(book, BookFace.TOP_EDGE)
        normal = np.asarray(normal, dtype=float)
        norm = np.linalg.norm(normal)
        if norm <= 1e-8:
            return 0.0
        z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
        cos_angle = np.clip(np.dot(normal, z_axis) / norm, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    @classmethod
    def _check_pose_constraint(cls, book: Book, constraint: PlaceConstraint | str) -> bool:
        """Check if current book orientation matches given constraint."""
        angle_z = cls._angle_to_world_z(book)
        return match_place_pose_constraint(
            angle_z, canonicalize_place_pose_constraint(str(constraint))
        )

    @classmethod
    def _match_any_pose_constraint(
        cls,
        book: Book,
        candidate_poses: list[PlaceConstraint] | Sequence[str],
    ) -> bool:
        if not candidate_poses:
            return True
        if any(canonicalize_place_pose_constraint(str(p)) == "any" for p in candidate_poses):
            return True
        return any(cls._check_pose_constraint(book, str(p)) for p in candidate_poses)

    def _predict_angle_to_world_z_by_roll(
        self, refer_rot: R, roll_deg: float
    ) -> float | None:
        if self._held_book is None:
            return None
        _, gp_ori = self._robot.get_grasp_point_pose()
        gp_rot = R.from_quat(gp_ori, scalar_first=True)
        top_normal_world = np.asarray(
            get_current_face_normal(self._held_book, BookFace.TOP_EDGE), dtype=float
        )
        top_norm = np.linalg.norm(top_normal_world)
        if top_norm <= 1e-8:
            return None
        top_normal_world /= top_norm
        top_normal_local = gp_rot.inv().apply(top_normal_world)
        cand_rot = refer_rot * R.from_euler("XYZ", [roll_deg, 0.0, 0.0], degrees=True)
        top_normal_cand = cand_rot.apply(top_normal_local)
        z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
        cos_angle = np.clip(float(np.dot(top_normal_cand, z_axis)), -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    def _sample_roll_for_pose_constraint(
        self,
        *,
        refer_rot: R,
        fallback_roll_deg: float,
        pose_constraint: str | None,
    ) -> float:
        pose = canonicalize_place_pose_constraint(str(pose_constraint or "any"))
        if not self._place_pose_template_enabled:
            return fallback_roll_deg
        if not self._ENABLE_PLACE_POSE_AUTO_ROLL:
            return fallback_roll_deg
        if pose in ("", "any"):
            return fallback_roll_deg

        # Assume shelf/shelf-space local +Z matches world +Z in this setup.
        best_roll = fallback_roll_deg
        best_error = np.inf
        for _ in range(self._AUTO_ROLL_SAMPLE_TRIES):
            roll = float(np.random.uniform(-180.0, 180.0))
            angle_z = self._predict_angle_to_world_z_by_roll(refer_rot, roll)
            if angle_z is None:
                return fallback_roll_deg
            err = place_pose_error_deg(angle_z, pose)
            if err <= 0.0:
                return roll
            if err < best_error:
                best_error = err
                best_roll = roll

        return best_roll

    def _region_area_filter(self, book: Book, space: ShelfSpace) -> bool:
        """Check if book center is within boundary of target space."""
        book_center = np.array(book.get_obb().center)
        space_obb = space.get_obb()
        is_in, dist = point_to_obb(space_obb, book_center)
        return is_in

    # ------------------------ public API ------------------------

    def solve(
        self,
        space: ShelfSpace,
        candidate_poses: list[PlaceConstraint],
        *,
        require_pose: bool = False,
    ) -> tuple[bool, list | None]:
        """Try to place the currently grasped book into the given space.

        Placement succeeds when any candidate pose satisfies the region and pose constraints.
        """
        if not self.is_in_region(space, candidate_poses, require_pose=require_pose):
            return False, None

        actions = [
            (self._env.plan_gripper, (False,)),  # release
        ]
        return True, actions

    def is_in_region(
        self,
        space: ShelfSpace,
        candidate_poses: list[PlaceConstraint],
        *,
        require_pose: bool = False,
    ) -> bool:
        """Check if the target book is already in a valid region."""
        self._place_target = space
        if self._held_book is None:
            # Lock onto the initially grasped book; later releases should not
            # invalidate region checks.
            self._held_book = self._env.get_grasped_object()

        if self._held_book is None:
            LOGGER.warning("[PlaceSolver] No object grasped for region check.")
            return False

        # position check
        if not self._region_area_filter(self._held_book, space):
            return False
        if require_pose and self._ENABLE_PLACE_POSE_RUNTIME_CHECKS:
            return self._match_any_pose_constraint(self._held_book, candidate_poses)
        return True

    def get_expected_orientation_auto(
        self,
        space: ShelfSpace,
        end_pos: np.ndarray | None = None,
        pose_constraint: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return shelf-facing orientation and retreat direction in world frame."""
        facing = np.asarray(space.facing, dtype=float)
        if np.linalg.norm(facing) < 1e-6:
            raise ValueError("ShelfSpace facing must be non-zero.")
        facing = facing / np.linalg.norm(facing)

        # Orientation forward points opposite the shelf-facing vector.
        face_forward = -facing

        # Simplified retreat: always move along the shelf opening direction.
        retreat_dir = facing

        up_hint = np.array([0.0, 0.0, 1.0], dtype=float)
        up = up_hint - np.dot(up_hint, face_forward) * face_forward
        if np.linalg.norm(up) < 1e-6:
            up_hint = np.array([0.0, 1.0, 0.0], dtype=float)
            up = up_hint - np.dot(up_hint, face_forward) * face_forward
        up = up / np.linalg.norm(up)
        left = np.cross(up, face_forward)
        left = left / np.linalg.norm(left)
        up = np.cross(face_forward, left)

        refer_rot = R.from_matrix(np.column_stack([face_forward, left, up]))

        _, gp_ori = self._robot.get_grasp_point_pose()
        gp_rot = R.from_quat(gp_ori, scalar_first=True)

        local_gp_rot = refer_rot.inv() * gp_rot
        local_gp_euler = local_gp_rot.as_euler("XYZ", degrees=True)

        # only keep roll; default is jitter, optionally sampled for place-pose tasks
        roll_jitter = np.random.uniform(
            -self._MAX_ROLL_JITTER_DEG, self._MAX_ROLL_JITTER_DEG
        )
        roll_deg = float(local_gp_euler[0] + roll_jitter)
        roll_deg = self._sample_roll_for_pose_constraint(
            refer_rot=refer_rot,
            fallback_roll_deg=roll_deg,
            pose_constraint=pose_constraint,
        )
        new_local_gp_euler = np.array(
            [roll_deg, 0.0, 0.0], dtype=float
        )
        new_local_gp_rot = R.from_euler("XYZ", new_local_gp_euler, degrees=True)

        new_gp_rot = refer_rot * new_local_gp_rot

        new_gp_quat = new_gp_rot.as_quat(scalar_first=True)
        # Orientation uses forward = -facing while preserving roll; retreat_dir
        # is the opening direction (facing).
        return new_gp_quat, retreat_dir

    def get_expected_orientation(
        self,
        space: ShelfSpace,
        pose: PlaceConstraint = "any",
    ) -> np.ndarray:
        """Get the expected end-effector orientation for evaluation.

        This is used for ablation or evaluation rather than actual placement.
        """
        pose = canonicalize_place_pose_constraint(str(pose))
        origin, rot = space.get_axes()
        rot_mat = rot.as_matrix()  # shape (3, 3)
        x_axis, y_axis, z_axis = rot_mat[:, 0], rot_mat[:, 1], rot_mat[:, 2]

        match pose:
            case "vertical":
                forward, up = -x_axis, z_axis
            case "horizontal":
                # Choose the shelf's lateral axis that is closer to world Z as "up"
                dot_pos = np.dot(y_axis, np.array([0.0, 0.0, 1.0]))
                dot_neg = np.dot(-y_axis, np.array([0.0, 0.0, 1.0]))
                up_axis = y_axis if abs(dot_pos) >= abs(dot_neg) else -y_axis
                forward, up = -x_axis, up_axis
            case "tilted":
                up = (y_axis + z_axis) / np.linalg.norm(y_axis + z_axis)
                forward = -x_axis  # keep forward into the space
            case _:
                target = parse_place_angle_constraint(pose)
                if target is not None:
                    dot_pos = np.dot(y_axis, np.array([0.0, 0.0, 1.0]))
                    dot_neg = np.dot(-y_axis, np.array([0.0, 0.0, 1.0]))
                    up_axis = y_axis if abs(dot_pos) >= abs(dot_neg) else -y_axis
                    theta = np.deg2rad(np.clip(target, 0.0, 90.0))
                    up = np.cos(theta) * z_axis + np.sin(theta) * up_axis
                    up = up / np.linalg.norm(up)
                    forward = -x_axis
                else:
                    forward, up = -x_axis, z_axis

        rot = R.from_matrix(np.column_stack([forward, np.cross(up, forward), up]))
        return rot.as_quat(scalar_first=True)

    def estimate(
        self,
        target: ShelfSpace,
        choice: PlaceConstraint,
    ):
        """Estimate distance/orientation error relative to a desired place pose."""
        gp_pos, gp_ori = self._env.robot.get_grasp_point_pose()
        pose = canonicalize_place_pose_constraint(str(choice))
        enforce_pose = bool(
            self._place_pose_template_enabled and self._ENABLE_PLACE_POSE_RUNTIME_CHECKS
        )
        effective_pose = pose if enforce_pose else "any"
        if self._held_book is None:
            self._held_book = self._env.get_grasped_object()
        if self._held_book is None:
            return {
                "robot_ee_pos": gp_pos.tolist(),
                "robot_ee_ori": gp_ori.tolist(),
                "distance": None,
                "delta_deg": None,
                "info": "no grasped object.",
            }

        target_center = target.get_obb().center
        local_h = target.get_obb().get_center_height_offset()
        target_refer = [target_center[0], target_center[1], target_center[2] - local_h]

        distance = np.linalg.norm(target_refer - gp_pos)
        angle_z = self._angle_to_world_z(self._held_book)
        delta_deg = (
            None
            if effective_pose == "any"
            else float(place_pose_error_deg(angle_z, effective_pose))
        )
        pose_ok = match_place_pose_constraint(angle_z, effective_pose)

        return {
            "robot_ee_pos": gp_pos.tolist(),
            "robot_ee_ori": gp_ori.tolist(),
            "distance": distance,
            "delta_deg": delta_deg,
            "angle_to_world_z_deg": angle_z,
            "pose_ok": pose_ok,
            "pose_constraint_used": effective_pose,
        }


def compute_free_space(env, c, placed_books, placed_decos):
    """Compute remaining free space inside a shelf space.

    Sweep order is top-to-bottom, then both lateral directions.

    Args:
        env: Study-room environment used for geometry queries.
        c: Shelf space to evaluate.
        placed_books: Books already occupying the space.
        placed_decos: Decorations already occupying the space.

    Returns:
        Free-space OBB and usable-volume ratio.
    """
    if not placed_books and not placed_decos:
        return c.get_obb(), 1.0
    has_deco = bool(placed_decos)
    has_books = bool(placed_books)

    space_obb = c.get_obb()
    center, axes, half = (
        space_obb.center,
        space_obb.axes,
        np.asarray(space_obb.half_extent, float),
    )
    R_w2l = axes.inv()
    space_min, space_max = -half, half

    # initialize cut bounds
    z_cut = space_min[2]
    y_cut_pos = space_min[1]  # for +Y sweep
    y_cut_neg = space_max[1]  # for -Y sweep

    # find first blocking bounds
    for obb in [b.get_obb() for b in placed_books] + [
        d.get_obb() for d in placed_decos
    ]:
        obb_local = obb.rotated(R_w2l)
        c_local = R_w2l.apply(obb.center - center)
        half_local = np.abs(obb_local.axes.as_matrix()) @ np.asarray(
            obb.half_extent, float
        )
        lo, hi = c_local - half_local, c_local + half_local
        z_cut = max(z_cut, hi[2])  # +Z→-Z (top→bottom)
        y_cut_pos = max(y_cut_pos, hi[1])  # +Y sweep (-Y→+Y)
        y_cut_neg = min(y_cut_neg, lo[1])  # -Y sweep (+Y→-Y)

    def sub_obb(ext):
        """Build a sub-OBB with given half-extents and occupancy ratio."""
        if np.any(ext <= 0):
            return None, 0.0
        ratio = np.prod(ext) / np.prod(half)
        return OrientedBBox(center, axes, tuple(ext)), float(ratio)

    # +Z→-Z: free region above first object
    z_free = np.clip(z_cut, space_min[2], space_max[2])
    top_free = sub_obb(np.array([half[0], half[1], (space_max[2] - z_free) / 2]))

    # +Y sweep (-Y→+Y)
    y_free_pos = np.clip(y_cut_pos, space_min[1], space_max[1])
    y_pos_free = sub_obb(np.array([half[0], (space_max[1] - y_free_pos) / 2, half[2]]))

    # -Y sweep (+Y→-Y)
    y_free_neg = np.clip(y_cut_neg, space_min[1], space_max[1])
    y_neg_free = sub_obb(np.array([half[0], (y_free_neg - space_min[1]) / 2, half[2]]))

    candidates = [c for c in (y_pos_free, y_neg_free) if c[0] and c[1] > 0]
    # Only allow top placement when stacking on books, not decorations.
    if has_books and not has_deco:
        if top_free[0] and top_free[1] > 0:
            candidates.append(top_free)
    if not candidates:
        return None, 0.0
    return max(candidates, key=lambda x: x[1])
