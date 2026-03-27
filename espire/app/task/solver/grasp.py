"""Grasp solver for book pick actions."""

from typing import Literal, Sequence
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from distance3d.distance import point_to_rectangle
from espire.app.task.utils import (
    sample_from_box,
    sample_intersecting_from_box_and_sphere,
)
from espire.simulation.env.core.robot import Manipulator
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.book import (
    get_current_face_center,
    get_current_face_normal,
    get_facing_extent,
)
from espire.simulation.utils.geometry.spatial_transform import (
    OrientedBBox,
    axes_to_rotation,
    line_to_obb,
    point_to_obb,
)
from espire.utils.logger import get_logger

PickConstraint = Literal["spine", "top_edge", "bottom_edge", "fore_edge"]


class GraspSolver:
    """Face-aware grasp planner with designated region pre-check and sampling."""

    # Toggle: True = relaxed (current default), False = original stricter behavior.
    RELAXED: bool = True

    # motion/sampling limits (relaxed vs strict)
    _RELAXED_CFG = {
        "max_rot_change": 10.0,
        "max_pos_change": 0.15,
        "sample_points": 200,
        "half_x_extra_border": True,
        "half_y_min_border": True,
        "half_z_min_border": True,
        "direction_front_slack": True,
        "direction_side_mult": 2.0,  # border multiplier on lateral slack
        "line_dist_mult": 2.0,
        "use_sphere_sampling": True,
    }
    _STRICT_CFG = {
        "max_rot_change": 7.5,
        "max_pos_change": 0.1,
        "sample_points": 200,
        "half_x_extra_border": False,
        "half_y_min_border": False,  # original shrunk by border
        "half_z_min_border": False,
        "direction_front_slack": False,
        "direction_side_mult": 1.0,
        "line_dist_mult": 1.0,
        "use_sphere_sampling": False,  # original box-only
    }
    _SCALAR_FIRST: bool = True  # force wxyz ordering globally

    LOGGER = get_logger(__name__)

    # face -> list of (face_align, up_align) candidates
    CANDIDATES_GRASP_CHOICE: dict[str, list[tuple[BookFace, BookFace]]] = {
        "spine": [
            (BookFace.SPINE, BookFace.TOP_EDGE),
            (BookFace.SPINE, BookFace.BOTTOM_EDGE),
        ],
        "top_edge": [
            (BookFace.TOP_EDGE, BookFace.SPINE),
            (BookFace.TOP_EDGE, BookFace.FORE_EDGE),
        ],
        "bottom_edge": [
            (BookFace.BOTTOM_EDGE, BookFace.SPINE),
            (BookFace.BOTTOM_EDGE, BookFace.FORE_EDGE),
        ],
        "fore_edge": [
            (BookFace.FORE_EDGE, BookFace.TOP_EDGE),
            (BookFace.FORE_EDGE, BookFace.BOTTOM_EDGE),
        ],
    }

    def __init__(self, env: StudyRoomEnv):
        """Prepare solver with environment and robot handles."""
        assert env.robot is not None
        self._env: StudyRoomEnv = env
        self._robot: Manipulator = env.robot

        self._pick_target: Book | None = None
        self._exp_rot: R | None = None
        self._grasp_area: dict | None = None

    # --------------------- setup ---------------------

    def _set_pick_target(self, obj) -> None:
        """Assign the book to be grasped."""
        self._pick_target = obj

    # --------------------- config helpers ---------------------

    @property
    def _cfg(self):
        """Return active configuration (relaxed/strict)."""
        return self._RELAXED_CFG if self.RELAXED else self._STRICT_CFG

    # --------------------- core math helpers ----------------

    def _clamp_rotation(self, quat: np.ndarray, exp_rot: R) -> np.ndarray:
        """Move current quaternion toward exp_rot by at most _MAX_ROT_CHANGE degrees."""
        cur_rot = R.from_quat(quat, scalar_first=True)
        delta_rot = exp_rot * cur_rot.inv()
        delta_angle = np.rad2deg(delta_rot.magnitude())

        if delta_angle < 1e-3:
            return quat

        step_frac = min(1.0, self._cfg["max_rot_change"] / max(delta_angle, 1e-9))
        key_rots = R.from_quat(
            [cur_rot.as_quat(scalar_first=True), exp_rot.as_quat(scalar_first=True)],
            scalar_first=True,
        )
        slerp = Slerp([0.0, 1.0], key_rots)
        new_rot = slerp([step_frac])[0]
        return new_rot.as_quat(scalar_first=True)

    # --------------------- grasp area construction -----------

    def _build_expected_rotation(self, facing: BookFace, up_align: BookFace) -> R:
        """Compute gripper rotation aligning forward/up with given book faces."""
        forward = get_current_face_normal(self._pick_target, facing.opposite)
        up = get_current_face_normal(self._pick_target, up_align)
        return axes_to_rotation(forward, up)

    def _compute_grasp_area(
        self,
        facing: BookFace,
        up_align: BookFace,
    ) -> tuple[dict, R]:
        """Construct grasp volume and expected rotation for a face/up pair."""
        exp_rot = self._build_expected_rotation(facing, up_align)

        forward = get_current_face_normal(self._pick_target, facing.opposite)
        face_center = get_current_face_center(self._pick_target, facing)

        min_depth = self._robot.gripper_border_threshold()
        max_open, max_depth = self._robot.gripper_limits()
        max_depth += self._robot.gripper_border_threshold()

        half_x = (max_depth + min_depth) * 0.5
        if self._cfg["half_x_extra_border"]:
            # relaxed: give more room along approach axis so near-miss depth still counts
            half_x += self._robot.gripper_border_threshold()
        centre = face_center + forward * half_x

        y_size, z_size = get_facing_extent(self._pick_target, facing, up_align)
        border = self._robot.gripper_border_threshold()
        if self._cfg["half_y_min_border"]:
            # relaxed: no shrink by border, just keep a minimum
            half_y = (max_open - y_size) * 0.5
            half_y = max(half_y, border)
        else:
            # strict: shrink by border and clamp to epsilon
            half_y = (max_open - y_size) * 0.5 - border
            half_y = max(half_y, 1e-3)

        if self._cfg["half_z_min_border"]:
            half_z = z_size * 0.5
            half_z = max(half_z, border)
        else:
            half_z = z_size * 0.5 - border
            half_z = max(half_z, 1e-3)

        grasp_area = {
            "center": centre,
            "extent": np.array([half_x, half_y, half_z], dtype=float),
            "axes": exp_rot.as_matrix(),
        }
        return grasp_area, exp_rot

    def _region_area_filter(
        self,
        center: np.ndarray,
        axes: np.ndarray,
        extent: np.ndarray,
    ) -> bool:
        """Accept only if EE is close, roughly aligned, and in front of the grasp area."""
        gp_pos, gp_quat = self._robot.get_grasp_point_pose()
        rot_gp = R.from_quat(gp_quat, scalar_first=True)

        obb = OrientedBBox(center, R.from_matrix(axes), tuple(extent))
        _, dist = point_to_obb(obb, gp_pos)
        real_pos_threshold = self._get_real_pos_threshold()
        if dist > real_pos_threshold:
            return False

        f_gp = rot_gp.apply(np.array([1.0, 0.0, 0.0]))
        f_box = axes[:, 0]
        cos_ang = float(np.clip(np.dot(f_gp, f_box), -1.0, 1.0))
        if cos_ang <= 0:
            return False
        ang = np.degrees(np.arccos(cos_ang))
        if ang > self._cfg["max_rot_change"]:
            return False

        return True

    # --------------------- planning inner loops ----------------

    def _plan_from_points(
        self,
        points: Sequence[np.ndarray],
        orientations_wxyz: Sequence[np.ndarray],
    ) -> tuple[bool, list | None]:
        """Plan grasp given candidate grasp-point positions and orientations."""
        orientations = [
            q if self._SCALAR_FIRST else q[[1, 2, 3, 0]] for q in orientations_wxyz
        ]
        success, js, ee_pos, ee_ori, _ = self._env.plan_with_grasp_point(
            points, orientations
        )
        if not success:
            return False, None

        actions = [
            (self._env.plan_with_end_effector, ([ee_pos], [ee_ori])),
            (self._env.plan_gripper, (True,)),
        ]
        return True, actions

    def _get_real_pos_threshold(self) -> float:
        """Positional tolerance combining max move and gripper border."""
        border = self._robot.gripper_border_threshold()
        return self._cfg["max_pos_change"] + border * 2

    def _direction_filter(self) -> bool:
        """Check current gripper pose roughly faces the target and is nearby."""
        target_pos, _ = self._pick_target.get_world_pose()
        gp_pos, gp_ori = self._robot.get_grasp_point_pose()
        gp_rot = R.from_quat(gp_ori, scalar_first=True)
        target_trans = target_pos - gp_pos

        target_trans_local = gp_rot.inv().apply(target_trans)
        max_w, _ = self._robot.gripper_limits()
        border = self._robot.gripper_border_threshold()
        w_limit = max_w / 2 + border * self._cfg["direction_side_mult"]
        if self._cfg["direction_front_slack"]:
            is_facing = target_trans_local[0] >= -border  # small backward tolerance
        else:
            is_facing = target_trans_local[0] >= 0
        left_or_right = abs(target_trans_local[1]) > w_limit
        if (not is_facing) or left_or_right:
            return False

        taget_obb = self._pick_target.get_obb()
        gp_forward = gp_rot.apply(np.array([1.0, 0.0, 0.0]))
        _, dist = line_to_obb(gp_pos, gp_forward, taget_obb)
        if dist > border * self._cfg["line_dist_mult"]:
            return False

        return True

    def _try_one_candidate(
        self,
        facing: BookFace,
        up_align: BookFace,
        hard_fallback: bool,
        force: bool,
    ) -> tuple[bool, list | None]:
        """Build grasp area, region-check, sample, and plan."""
        grasp_area, exp_rot = self._compute_grasp_area(facing, up_align)
        c, a, e = grasp_area["center"], grasp_area["axes"], grasp_area["extent"]

        # designated region pre-check on area
        if (not force) and (not self._region_area_filter(c, a, e)):
            return False, None

        # current EE pose; rotate toward target bounded by _MAX_ROT_CHANGE
        gp_pos, gp_quat = self._robot.get_grasp_point_pose()
        if force:
            gp_quat = exp_rot.as_quat(scalar_first=True)
        else:
            gp_quat = self._clamp_rotation(gp_quat, exp_rot)

        # primary sampler: sphere∩box towards current EE (or box only if strict)
        real_max_pos_change = self._get_real_pos_threshold()

        a_rot = R.from_matrix(a)
        sample_n = self._cfg["sample_points"]
        if force:
            pts: list[np.ndarray] = sample_from_box(c, a_rot, e, sample_n)
        elif self._cfg["use_sphere_sampling"]:
            # Biased sampler: focus around current grasp point within a sphere, fallback to full box
            pts: list[np.ndarray] = sample_intersecting_from_box_and_sphere(
                c, a_rot, e, gp_pos, real_max_pos_change, sample_n
            )
            if not pts:
                pts = sample_from_box(c, a_rot, e, sample_n)
        else:
            # Strict: uniform in box only (matches original behavior)
            pts = sample_from_box(c, a_rot, e, sample_n)

        if pts:
            oris = [gp_quat] * len(pts)
            ok, acts = self._plan_from_points(pts, oris)
            if ok:
                return True, acts

        # fallback sampler: dense uniform in box
        if hard_fallback:
            pts2: list[np.ndarray] = sample_from_box(c, a_rot, e, sample_n)
            if pts2:
                q_xyzw = exp_rot.as_quat(scalar_first=True)
                oris2 = [q_xyzw] * len(pts2)
                ok, acts = self._plan_from_points(pts2, oris2)
                if ok:
                    return True, acts

        return False, None

    # --------------------- public API ------------------------

    def solve(
        self,
        target: Book,
        candidate_choice: list[PickConstraint],
        *,
        hard_fallback: bool = True,
        try_both_orders_for_any: bool = False,
        force: bool = False,
    ) -> tuple[bool, list | None]:
        """Plan a grasp for the given target with optional fallback search."""
        self._set_pick_target(target)

        if (not force) and (not self._direction_filter()):
            return False, None

        if "any" in candidate_choice:
            candidates = []
            for v in self.CANDIDATES_GRASP_CHOICE.values():
                candidates.extend(v)
                if try_both_orders_for_any:
                    candidates.extend([(u, f) for (f, u) in v])
        else:
            candidates = []
            for choice in candidate_choice:
                if choice not in self.CANDIDATES_GRASP_CHOICE:
                    raise ValueError(f"Unknown choices : {choice}")
                candidates.extend(list(self.CANDIDATES_GRASP_CHOICE[choice]))

        for facing, up_align in candidates:
            ok, acts = self._try_one_candidate(
                facing, up_align, hard_fallback, force
            )
            if ok:
                return True, acts

        return False, None

    def solve_pose(
        self,
        target: Book,
        facing: BookFace,
        up_align: BookFace,
        *,
        hard_fallback: bool = True,
        force: bool = False,
    ) -> tuple[bool, list | None]:
        """Plan a grasp for a specific face/up alignment pair."""
        self._set_pick_target(target)

        if (not force) and (not self._direction_filter()):
            return False, None

        return self._try_one_candidate(facing, up_align, hard_fallback, force)

    # --------------------- state evaluation ------------------------

    def is_in_region(
        self,
        target: Book,
        candidate_choice: list[PickConstraint],
        *,
        try_both_orders_for_any: bool = False,
    ) -> bool:
        """
        Check whether the current EE pose is already in a valid grasp region.

        Args:
            target: Target book to check against.
            choice: Grasp face choice ("spine", "top_edge", etc. or "any").
            try_both_orders_for_any: If True, also test swapped (up, front) pairs.

        Returns:
            True if the current EE is already within any valid grasp area.
        """
        self._set_pick_target(target)

        if not self._direction_filter():
            return False

        if "any" in candidate_choice:
            candidates = []
            for v in self.CANDIDATES_GRASP_CHOICE.values():
                candidates.extend(v)
                if try_both_orders_for_any:
                    candidates.extend([(u, f) for (f, u) in v])
        else:
            candidates = []
            for choice in candidate_choice:
                if choice not in self.CANDIDATES_GRASP_CHOICE:
                    raise ValueError(f"Unknown choice: {choice}")
                candidates.extend(list(self.CANDIDATES_GRASP_CHOICE[choice]))

        # check each candidate grasp area
        for facing, up_align in candidates:
            grasp_area, _ = self._compute_grasp_area(facing, up_align)
            c, a, e = grasp_area["center"], grasp_area["axes"], grasp_area["extent"]

            if self._region_area_filter(c, a, e):
                return True

        return False

    def get_expected_orientation(
        self,
        target: Book,
        choice: PickConstraint,
        *,
        try_both_orders_for_any: bool = False,
    ) -> np.ndarray | None:
        """
        Compute the ground-truth expected end-effector orientation for a given target and grasp choice.

        Args:
            target: The target book to grasp.
            choice: Grasp face choice ("spine", "top_edge", "bottom_edge", "fore_edge", or "any").
            try_both_orders_for_any: If True, also consider swapped (front, up) pairs for "any".

        Returns:
            Quaternion (np.ndarray, wxyz order) representing the expected gripper orientation,
            or None if no valid candidate found.
        """
        self._set_pick_target(target)

        # --- collect candidate face combinations
        if choice == "any":
            candidates: list[tuple[BookFace, BookFace]] = []
            for v in self.CANDIDATES_GRASP_CHOICE.values():
                candidates.extend(v)
                if try_both_orders_for_any:
                    candidates.extend([(u, f) for (f, u) in v])
        else:
            if choice not in self.CANDIDATES_GRASP_CHOICE:
                raise ValueError(f"Unknown choice: {choice}")
            candidates = list(self.CANDIDATES_GRASP_CHOICE[choice])

        # --- compute expected rotation for each candidate
        orientations = []
        for face_align, up_align in candidates:
            exp_rot = self._build_expected_rotation(face_align, up_align)
            q = exp_rot.as_quat(scalar_first=True)  # wxyz
            orientations.append(q)

        # --- return first or None
        if not orientations:
            return None
        return orientations[0]

    def get_expected_orientation_auto(
        self, target: Book, end_pos: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pick a grasp-facing orientation and a retreat direction in world frame."""
        self._set_pick_target(target)

        candidates = []
        for choice in self.CANDIDATES_GRASP_CHOICE:
            candidates.extend(list(self.CANDIDATES_GRASP_CHOICE[choice]))

        if end_pos is None:
            raise ValueError("end_pos must be provided.")

        rot_choice = None
        retreat_dir = None
        min_dist = 1e10
        for facing, up_align in candidates:
            center = get_current_face_center(target, facing)
            forward = get_current_face_normal(target, facing.opposite)
            up = get_current_face_normal(target, up_align)
            face_normal = get_current_face_normal(target, facing)
            left = np.cross(up, forward)
            left = left / np.linalg.norm(left)

            if forward[2] > 1e-2:
                continue

            width, height = get_facing_extent(target, facing, up_align)
            rect_axes = np.stack([left, up])

            DTYPE = np.float64

            dist, _ = point_to_rectangle(
                np.asarray(end_pos, dtype=DTYPE),
                np.asarray(center, dtype=DTYPE),
                rect_axes,
                np.asarray([width, height], dtype=DTYPE),
            )
            self.LOGGER.debug(
                "Auto orientation candidate facing=%s up_align=%s dist=%.6f",
                facing,
                up_align,
                dist,
            )

            if dist < min_dist:
                min_dist = dist
                rot_choice = axes_to_rotation(forward, up)
                if np.linalg.norm(face_normal) > 1e-6:
                    retreat_dir = face_normal / np.linalg.norm(face_normal)

        if rot_choice is None:
            raise ValueError("No valid candidate found.")

        q = rot_choice.as_quat(scalar_first=True)  # wxyz
        if retreat_dir is None:
            retreat_dir = -rot_choice.apply(np.array([1.0, 0.0, 0.0]))
            retreat_dir = retreat_dir / np.linalg.norm(retreat_dir)
        # Orientation faces the selected graspable face; retreat_dir is the
        # outward normal of that face for backing away (both in world frame).
        self.LOGGER.debug("Auto orientation selected q(wxyz)=%s", q)
        return q, retreat_dir

    def estimate(
        self,
        target: Book,
        choice: PickConstraint,
    ):
        """Estimate distance/orientation error for a grasp choice."""
        gp_pos, gp_ori = self._env.robot.get_grasp_point_pose()
        if choice == "any":
            candidates = []
            for v in self.CANDIDATES_GRASP_CHOICE.values():
                candidates.extend(v)
        elif choice in self.CANDIDATES_GRASP_CHOICE:
            candidates = self.CANDIDATES_GRASP_CHOICE[choice]
        else:
            return {
                "robot_ee_pos": gp_pos.tolist(),
                "robot_ee_ori": gp_ori.tolist(),
                "distance": None,
                "delta_deg": None,
                "info": "no valid choice.",
            }

        min_dist = 1e10
        delta_deg = 1e10
        for facing, top in candidates:
            target_center = get_current_face_center(target, facing)
            forward = get_current_face_normal(target, facing.opposite)
            up = get_current_face_normal(target, top)
            exp_ori = axes_to_rotation(forward, up).as_quat(scalar_first=True)
            distance = np.linalg.norm(target_center - gp_pos)
            if distance < min_dist:
                min_dist = distance
                dot = np.clip(np.abs(np.dot(gp_ori, exp_ori)), -1.0, 1.0)
                delta_deg = np.rad2deg(2 * np.arccos(dot))

        return {
            "robot_ee_pos": gp_pos.tolist(),
            "robot_ee_ori": gp_ori.tolist(),
            "distance": float(min_dist) if min_dist < 1e9 else None,
            "delta_deg": float(delta_deg) if delta_deg < 1e9 else None,
        }
