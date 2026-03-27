"""Book grasp/place solver used by the task environment."""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from espire.app.task.utils import (
    sample_from_box,
    sample_intersecting_from_box_and_sphere,
)
from espire.simulation.env.core.env import BaseEnv
from espire.simulation.env.core.object import GroundableBox
from espire.simulation.env.core.robot import Manipulator
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.utils.book import (
    get_current_face_center,
    get_current_face_normal,
    get_facing_extent,
)
from espire.simulation.utils.geometry.spatial_transform import (
    axes_to_rotation,
)
from espire.utils.logger import get_logger


class BookManipulationSolver:
    """Book grasp/place solver for books with relaxed/strict tunables."""

    # Toggle: True = relaxed (default), False = original stricter behavior.
    RELAXED: bool = True
    _RELAXED_CFG = {
        "max_pos_change": 0.15,
        "max_rot_change": 20.0,
        "sample_points": 200,
        "half_x_extra_border": True,
        "half_y_min_border": True,
        "half_z_min_border": True,
    }
    _STRICT_CFG = {
        "max_pos_change": 0.08,
        "max_rot_change": 5.0,
        "sample_points": 50,
        "half_x_extra_border": False,
        "half_y_min_border": False,
        "half_z_min_border": False,
    }
    LOGGER = get_logger(__name__)

    def __init__(
        self,
        env: BaseEnv,
        robot: Manipulator,
        target_book: Book,
        target_place: GroundableBox = None,
    ):
        """Store environment handles and targets for grasp/place planning."""
        self._env = env
        self._robot = robot
        self._pick_target = target_book
        self._place_target = target_place
        self._exp_rot: R | None = None  # desired end‑effector orientation (Rotation)

    @property
    def _cfg(self):
        """Return the active configuration (relaxed vs. strict)."""
        return self._RELAXED_CFG if self.RELAXED else self._STRICT_CFG

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _clamp_rotation(self, quat: np.ndarray, exp_rot: R) -> np.ndarray:
        """Move current quaternion **toward** the expected orientation.

        Always shrink the orientation gap, but never exceed ``_MAX_ROT_CHANGE``
        degrees in a single call. If the gap itself is ≤ threshold, snap
        *directly* to the target orientation.
        """
        cur_rot = R.from_quat(quat, scalar_first=True)
        delta_rot = exp_rot * cur_rot.inv()  # rotation bringing cur → exp
        delta_angle = np.rad2deg(delta_rot.magnitude())

        # nothing to do if already aligned (numerical noise guard)
        if delta_angle < 1e-3:
            return quat

        # fraction of the gap we are allowed to traverse this step
        step_frac = min(1.0, self._cfg["max_rot_change"] / delta_angle)

        # SLERP between current and expected rotation
        key_rots = R.from_quat(
            [cur_rot.as_quat(scalar_first=True), exp_rot.as_quat(scalar_first=True)],
            scalar_first=True,
        )
        slerp = Slerp([0, 1], key_rots)
        new_rot = slerp([step_frac])[0]
        return new_rot.as_quat(scalar_first=True)

    # ------------------------------------------------------------------
    # Grasp‑area construction
    # ------------------------------------------------------------------

    def update_grasp_area_spine_top(self) -> None:
        """Re‑compute feasible grasp volume and store expected orientation."""
        # 1) define book local frame so that gripper faces spine
        forward = get_current_face_normal(self._pick_target, BookFace.FORE_EDGE)
        up = get_current_face_normal(self._pick_target, BookFace.TOP_EDGE)
        self._exp_rot = axes_to_rotation(
            forward, up
        )  # 3×3 rotation matrix (col‑major)

        # 2) compute grasp volume centre and extents in world frame
        face_center = get_current_face_center(self._pick_target, BookFace.SPINE)
        min_depth = self._robot.gripper_border_threshold()
        max_open, max_depth = self._robot.gripper_limits()
        border = self._robot.gripper_border_threshold()
        half_x = (max_depth + min_depth) / 2
        if self._cfg["half_x_extra_border"]:
            half_x += border  # extra depth slack to tolerate near-miss
        centre = face_center + forward * half_x
        y_size, z_size = get_facing_extent(
            self._pick_target, BookFace.SPINE, BookFace.TOP_EDGE
        )
        if self._cfg["half_y_min_border"]:
            half_y = max((max_open - y_size) / 2, border)  # relaxed: do not shrink by border
        else:
            half_y = max((max_open - y_size) / 2 - border, 1e-3)  # strict: shrink by border
        if self._cfg["half_z_min_border"]:
            half_z = max(z_size / 2, border)
        else:
            half_z = max(z_size / 2 - border, 1e-3)

        self._grasp_area = {
            "center": centre,
            "extent": [half_x, half_y, half_z],
            "axes": self._exp_rot,
        }

        return self._grasp_area

    def update_grasp_area_spine_bottom(self) -> None:
        """Re‑compute feasible grasp volume and store expected orientation."""
        # 1) define book local frame so that gripper faces spine
        forward = get_current_face_normal(self._pick_target, BookFace.FORE_EDGE)
        up = get_current_face_normal(self._pick_target, BookFace.BOTTOM_EDGE)
        self._exp_rot = axes_to_rotation(
            forward, up
        )  # 3×3 rotation matrix (col‑major)

        # 2) compute grasp volume centre and extents in world frame
        face_center = get_current_face_center(self._pick_target, BookFace.SPINE)
        min_depth = self._robot.gripper_border_threshold()
        max_open, max_depth = self._robot.gripper_limits()
        border = self._robot.gripper_border_threshold()
        half_x = (max_depth + min_depth) / 2
        if self._cfg["half_x_extra_border"]:
            half_x += border
        centre = face_center + forward * half_x
        y_size, z_size = get_facing_extent(
            self._pick_target, BookFace.SPINE, BookFace.TOP_EDGE
        )
        if self._cfg["half_y_min_border"]:
            half_y = max((max_open - y_size) / 2, border)
        else:
            half_y = max((max_open - y_size) / 2 - border, 1e-3)
        if self._cfg["half_z_min_border"]:
            half_z = max(z_size / 2, border)
        else:
            half_z = max(z_size / 2 - border, 1e-3)

        self._grasp_area = {
            "center": centre,
            "extent": [half_x, half_y, half_z],
            "axes": self._exp_rot,
        }

        return self._grasp_area

    def update_grasp_area_fore_top(self) -> None:
        """Re‑compute feasible grasp volume and store expected orientation."""
        # 1) define book local frame so that gripper faces spine
        forward = get_current_face_normal(self._pick_target, BookFace.SPINE)
        up = get_current_face_normal(self._pick_target, BookFace.TOP_EDGE)
        self._exp_rot = axes_to_rotation(
            forward, up
        )  # 3×3 rotation matrix (col‑major)

        # 2) compute grasp volume centre and extents in world frame
        face_center = get_current_face_center(self._pick_target, BookFace.SPINE)
        min_depth = self._robot.gripper_border_threshold()
        max_open, max_depth = self._robot.gripper_limits()
        border = self._robot.gripper_border_threshold()
        half_x = (max_depth + min_depth) / 2
        if self._cfg["half_x_extra_border"]:
            half_x += border
        centre = face_center + forward * half_x
        y_size, z_size = get_facing_extent(
            self._pick_target, BookFace.SPINE, BookFace.TOP_EDGE
        )
        if self._cfg["half_y_min_border"]:
            half_y = max((max_open - y_size) / 2, border)
        else:
            half_y = max((max_open - y_size) / 2 - border, 1e-3)
        if self._cfg["half_z_min_border"]:
            half_z = max(z_size / 2, border)
        else:
            half_z = max(z_size / 2 - border, 1e-3)

        self._grasp_area = {
            "center": centre,
            "extent": [half_x, half_y, half_z],
            "axes": self._exp_rot,
        }

        return self._grasp_area

    def update_grasp_area_fore_bottom(self) -> None:
        """Re‑compute feasible grasp volume and store expected orientation."""
        # 1) define book local frame so that gripper faces spine
        forward = get_current_face_normal(self._pick_target, BookFace.SPINE)
        up = get_current_face_normal(self._pick_target, BookFace.BOTTOM_EDGE)
        self._exp_rot = axes_to_rotation(
            forward, up
        )  # 3×3 rotation matrix (col‑major)

        # 2) compute grasp volume centre and extents in world frame
        face_center = get_current_face_center(self._pick_target, BookFace.SPINE)
        min_depth = self._robot.gripper_border_threshold()
        max_open, max_depth = self._robot.gripper_limits()
        border = self._robot.gripper_border_threshold()
        half_x = (max_depth + min_depth) / 2
        if self._cfg["half_x_extra_border"]:
            half_x += border
        centre = face_center + forward * half_x
        y_size, z_size = get_facing_extent(
            self._pick_target, BookFace.SPINE, BookFace.TOP_EDGE
        )
        if self._cfg["half_y_min_border"]:
            half_y = max((max_open - y_size) / 2, border)
        else:
            half_y = max((max_open - y_size) / 2 - border, 1e-3)
        if self._cfg["half_z_min_border"]:
            half_z = max(z_size / 2, border)
        else:
            half_z = max(z_size / 2 - border, 1e-3)

        self._grasp_area = {
            "center": centre,
            "extent": [half_x, half_y, half_z],
            "axes": self._exp_rot,
        }

        return self._grasp_area

    # ------------------------------------------------------------------
    # Core solving routines
    # ------------------------------------------------------------------

    def _solve_grasp(self):
        """Search for a feasible grasp by sampling inside the grasp volume."""
        # 1) update goal pose / grasp region
        check = [
            self.update_grasp_area_spine_top,
            self.update_grasp_area_fore_top,
            self.update_grasp_area_spine_bottom,
            self.update_grasp_area_fore_bottom,
        ]
        for c in check:
            c()
            # 2) get current EE pose & rotate toward target (bounded)
            gp_pos, gp_quat = self._robot.get_grasp_point_pose()
            gp_quat = self._clamp_rotation(gp_quat, self._exp_rot)

            # 3) sample candidate approach points inside grasp volume
            if self.RELAXED:
                # Bias samples near current grasp point first; fall back to full box
                points = sample_intersecting_from_box_and_sphere(
                    self._grasp_area["center"],
                    self._grasp_area["axes"],
                    self._grasp_area["extent"],
                    gp_pos,
                    self._cfg["max_pos_change"],
                    self._cfg["sample_points"],
                )
                if not points:
                    points = sample_from_box(
                        self._grasp_area["center"],
                        self._grasp_area["axes"],
                        self._grasp_area["extent"],
                        self._cfg["sample_points"],
                    )
            else:
                # Strict: uniform in box only
                points = sample_from_box(
                    self._grasp_area["center"],
                    self._grasp_area["axes"],
                    self._grasp_area["extent"],
                    self._cfg["sample_points"],
                )
            orientations = [gp_quat] * len(points)
            result = self._env.plan_with_grasp_point(points, orientations)
            if result[0]:
                return result

        return result

    # ------------------------------------------------------------------
    def solve_grasp(self):
        """Plan high-level actions to grasp the target book."""
        success, js, ee_pos, ee_ori, _ = self._solve_grasp()
        if not success:
            return False, None

        # high‑level action list for controller/executor
        actions = [
            (self._env.plan_with_end_effector, ([ee_pos], [ee_ori])),
            (self._env.plan_gripper, (True,)),
        ]
        return True, actions

    def force_solve_grasp(self):
        """Aggressively search the grasp volume ignoring current pose bias."""
        # 1) update goal pose / grasp region
        self.update_grasp_area_spine_top()

        # Force mode: ignore current pose; uniformly search the whole grasp box
        # to find any feasible IK solution.
        points = sample_from_box(
            self._grasp_area["center"],
            self._grasp_area["axes"],
            self._grasp_area["extent"],
            self._cfg["sample_points"],
        )
        orientations = [self._exp_rot.as_quat(scalar_first=True)] * len(points)
        success, js, ee_pos, ee_ori, _ = self._env.plan_with_grasp_point(
            points, orientations
        )
        if not success:
            self.LOGGER.warning("force_solve_grasp failed: no feasible IK found")
            return False, None

        actions = [
            (self._env.plan_with_end_effector, ([ee_pos], [ee_ori])),
            (self._env.plan_gripper, (True,)),
        ]
        return True, actions

    def _solve_place_pose(self):
        """Enumerate feasible place orientations based on shelf and book size."""
        bw, bh = self._pick_target.width, self._pick_target.height
        sobb = self._place_target.get_obb()
        sw, sh = sobb.half_extent[0] * 2, sobb.half_extent[2] * 2

        candidates = []
        if bw < sw and bh < sh:
            candidates.append((BookFace.SPINE, BookFace.TOP_EDGE))
        if bw < sh and bh < sw:
            candidates.append((BookFace.SPINE, BookFace.FRONT_COVER))
            candidates.append((BookFace.SPINE, BookFace.BACK_COVER))

        return candidates

    def _numericalize_place_pose(self, facing: BookFace, top: BookFace) -> R:
        """Convert a (facing, top) face choice into a rotation."""
        front_normal = get_current_face_normal(self._pick_target, facing.opposite)
        top_normal = get_current_face_normal(self._pick_target, top)
        b_rot = axes_to_rotation(front_normal, top_normal)
        e_rot = self._place_target.get_obb().axes
        return e_rot * b_rot.inv()

    def _get_rotation_of_closest_place_pose(self, book_quat, candidates):
        """Pick the candidate orientation closest to current book orientation."""
        # 1) Candidate rotations (already R objects)
        cand_rots: list[R] = [
            self._numericalize_place_pose(facing, top) for facing, top in candidates
        ]

        # 2) Current rotation of the target book
        cur_b_rot = R.from_quat(book_quat, scalar_first=True)

        # 3) Relative rotation ΔR = R_cand · R_cur⁻¹, take smallest angle
        cur_inv = cur_b_rot.inv()
        delta_rots = [cand * cur_inv for cand in cand_rots]  # ΔR_i

        angles = np.array([dr.magnitude() for dr in delta_rots])  # radians

        idx = int(np.argmin(angles))
        best_rot = cand_rots[idx]

        return best_rot

    def _get_place_translation(self):
        """Compute translation delta from current book pose to target space."""
        obb1 = self._pick_target.get_obb()
        obb2 = self._place_target.get_obb()

        dxy = obb2.center[:2] - obb1.center[:2]

        bottom1 = obb1.center[2] - obb1.get_center_height_offset()
        bottom2 = obb2.center[2] - obb2.get_center_height_offset() + 0.005
        dz = bottom2 - bottom1

        delta = np.array([dxy[0], dxy[1], dz], dtype=float)
        dist = np.linalg.norm(delta)

        if dist > self._MAX_POS_CHANGE and dist > 1e-9:
            delta *= self._MAX_POS_CHANGE / dist

        return delta

    def _solve_place(
        self,
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        delta_trans: np.ndarray,
        new_ori: np.ndarray,
        *,
        max_trials: int = 6,
        shrink_ratio: float = 0.5,
        min_step: float = 1e-4,
    ):
        """Iterate toward the placement pose with shrinking translation steps."""
        cur_ori = R.from_quat(cur_q, scalar_first=True)

        # Normalise once for safety
        delta = delta_trans.astype(float)
        base_len = np.linalg.norm(delta)

        if base_len < min_step:  # Almost no movement needed
            return cur_pos, cur_ori

        # Pre‑format orientation for planner
        target_q = new_ori

        # Try progressively shorter steps
        scale = 1.0
        for _ in range(max_trials):
            step = delta * scale
            if np.linalg.norm(step) < min_step:
                break

            tgt_pos = (cur_pos + step).tolist()

            plan = self._env.plan_with_grasped_object(
                pos=[tgt_pos],
                ori=[target_q],
            )

            if plan:  # truthy ⇒ planning succeeded
                return np.asarray(tgt_pos, dtype=float), new_ori

            scale *= shrink_ratio  # shrink and retry

        # All trials failed → fall back to original pose
        return np.asarray(cur_pos, dtype=float), cur_ori

    def solve_place(self):
        """Plan high-level actions to place the grasped book."""
        candidates = self._solve_place_pose()
        if len(candidates) == 0:
            return False, None

        book_pos, book_quat = self._pick_target.get_world_pose()
        best_rot = self._get_rotation_of_closest_place_pose(book_quat, candidates)
        new_ori = self._clamp_rotation(book_quat, best_rot)
        delta_trans = self._get_place_translation()

        final_pos, final_ori = self._solve_place(
            book_pos, book_quat, delta_trans, new_ori
        )

        self._env.plan_with_grasped_object(pos=[], ori=[])
        # high-level action list for controller/executor

        # TODO: implement better place planning
        actions = [
            (self._env.plan_with_grasped_object, ([final_pos], [final_ori])),
            (self._env.plan_gripper, (False,)),
        ]
        return True, actions
