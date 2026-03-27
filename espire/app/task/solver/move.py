"""Motion solver for moving a grasped object toward target poses."""

from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.app.task.solver.grasp import GraspSolver
from espire.app.task.solver.place import PlaceSolver
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.geometry.spatial_transform import point_to_obb
from espire.utils.logger import get_logger

_UNSET = object()


class MoveSolver:
    """Reachability search for moving toward a target pose.

    Algorithm overview (high-level flow, using in-code variable names):
    1) Orientation basis (`in_mask`, `expected_override`, `next_ori`):
       - If `in_mask` is True, `next_ori` comes from the task solver's
         auto-orientation result.
       - If `in_mask` is False, `anchor_pos` is chosen as
         `mask_anchor_pos` (sampled from execution mask) or fallback
         `target_center`, and `expected_override` keeps the current local
         roll while aligning +X to the anchor direction.
    2) Exact planning (`end_pos`, `direction_vec`, `probe_orientation`):
       - Probe `end_pos` (and `end_pos` offset by `step_size`) along
         `direction_vec`.
       - If `in_mask` is False, `probe_orientation` recomputes each
         probe orientation as position -> `anchor_pos`.
    3) Projected backoff planning on failure
       (`backoff_direction`, `backoff_origin`):
       - `dir_a` is the preferred backoff-forward direction (the direction used
         before negation in `make_probe`), typically from solver/geometry.
       - `dir_b` is the direction from current grasp point to `end_pos`.
       - `backoff_direction` is the normalized weighted sum of `dir_a` and
         `dir_b`; weights default to a distance-based ratio capped at 2:1
         (dir_b:dir_a) with `_BACK_OFFSET`.
       - `backoff_origin` is the projection of `end_pos` onto the ray from the
         current grasp point along `backoff_direction` when enabled.
       - Backoff sampling uses `base_pos - backoff_direction * offset`, so a
         larger offset moves farther away from `backoff_origin`.
       - During backoff, probe orientations reuse the plan provider.
    4) Execute plan and rollback (`execute_during_plan`, `_restore_state`):
       - If execution fails, rollback via `_restore_state`.
    """

    LOGGER = get_logger(__name__)

    _MAX_BACKOFF_DISTANCE = 1.0
    _BACK_OFFSET = 0.4
    _DIR_EPS = 1e-6
    _STEP_SIZE = 0.02
    _BACKOFF_COARSE_STEP = 0.1
    _BACKOFF_FINE_STEP = 0.02
    _PERTURB_RADIUS = 0.01
    _MIN_DIR_PERTURB_DEG_SOLVER = 7.5
    _MAX_DIR_PERTURB_DEG_SOLVER = 15.0
    _MIN_DIR_PERTURB_DEG_ANCHOR = 15.0
    _MAX_DIR_PERTURB_DEG_ANCHOR = 30.0
    _PICK_PROBE_AXIS_SCALE = np.array([3.0, 3.0, 3.0])
    _PLACE_PROBE_AXIS_SCALE = np.array([3.0, 3.0, 3.0])
    _PLACE_BACKOFF_MIN_FRONT_DISTANCE = 0.4
    _PLACE_SHELF_X_TOL = 0.02
    _RANDOM_TRIES = 20

    def __init__(
        self,
        env: StudyRoomEnv,
        action_type: str | None = None,
        rotation_type: str | list[str] | None = None,
    ):
        """Initialize with environment and robot handles."""
        assert env.robot is not None
        self._env: StudyRoomEnv = env
        self._robot = env.robot
        self._action_type: str | None = action_type
        self._rotation_type: str | list[str] | None = rotation_type
        self._reference_rotation: R | None = None
        self._expected_orientation: np.ndarray | None = None
        self._has_moved: bool = False
        self._goal_target = None
        self._grounded: bool = False
        self._action_constraint: str | None = None
        self._task_solver: GraspSolver | PlaceSolver | None = None

    def set(
        self,
        *,
        action_type: str | None | object = _UNSET,
        rotation_type: str | list[str] | None | object = _UNSET,
        reference_rotation: R | None | object = _UNSET,
        action_constraint: str | None | object = _UNSET,
        goal_target: object = _UNSET,
        grounded: bool | object = _UNSET,
        task_solver: object = _UNSET,
    ) -> None:
        """Update one or more solver settings in a single call."""
        if action_type is not _UNSET:
            self._action_type = action_type
        if rotation_type is not _UNSET:
            self._rotation_type = rotation_type
        if reference_rotation is not _UNSET:
            self._reference_rotation = reference_rotation
        if action_constraint is not _UNSET:
            self._action_constraint = action_constraint
            self._expected_orientation = None
        if goal_target is not _UNSET:
            self._goal_target = goal_target
            self._expected_orientation = None
            self._has_moved = False
        if grounded is not _UNSET:
            self._grounded = grounded
        if task_solver is not _UNSET:
            self._task_solver = task_solver
            self._expected_orientation = None

    def _get_auto_orientation_and_retreat(
        self, end_pos: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._task_solver is None:
            raise ValueError("No solver to compute expected orientation.")
        if isinstance(self._task_solver, PlaceSolver):
            return self._task_solver.get_expected_orientation_auto(
                self._goal_target,
                end_pos,
                pose_constraint=self._action_constraint,
            )
        return self._task_solver.get_expected_orientation_auto(self._goal_target, end_pos)

    def _get_expected_orientation(self, end_pos=None, auto_target: bool = False):
        """Get the expected gripper orientation for the current goal."""
        if auto_target:
            self._action_constraint = "any"
            if self._task_solver is None:
                raise ValueError("No solver to compute expected orientation.")
            (
                self._expected_orientation,
                _,
            ) = self._get_auto_orientation_and_retreat(end_pos)
        else:
            if self._expected_orientation is None:
                if (not self._grounded) or self._goal_target is None:
                    raise ValueError(
                        "No grounded target to compute expected orientation."
                    )
                if self._task_solver is None:
                    raise ValueError("No solver to compute expected orientation.")
                if self._action_constraint is None:
                    raise ValueError("No action constraint for expected orientation.")
                self._expected_orientation = self._task_solver.get_expected_orientation(
                    self._goal_target, self._action_constraint
                )

        if self._expected_orientation is None:
            self.LOGGER.warning(
                "Failed to compute expected orientation with end_pos=%s, auto_target=%s, action_constraint=%s.",
                end_pos,
                auto_target,
                self._action_constraint,
            )
            raise ValueError("Failed to compute expected orientation.")

        return self._expected_orientation

    def _make_next_orientation(
        self,
        rotation_delta: float | list[float] | None = None,
        end_pos=None,
        auto_target: bool = False,
        expected_orientation_override: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Compute the next orientation by adjusting specified local axes.

        The local frame is defined by the expected orientation.
        """
        # ------------------------------------------------------
        # 1) Parse rotation_type into a set of free local axes
        # ------------------------------------------------------
        rot = self._rotation_type

        if rot is None:
            raise ValueError("MoveSolver rotation_type not set.")

        if rot == "3d":
            return None

        if isinstance(rot, str):
            if rot == "none":
                free_axes = []
            else:
                free_axes = [rot]
        else:
            free_axes = list(rot)

        # Match local XYZ (X=roll, Y=pitch, Z=yaw).
        axis_map = {"roll": 0, "pitch": 1, "yaw": 2}
        free_axis_idx = {axis_map[a] for a in free_axes if a in axis_map}

        # ------------------------------------------------------
        # 2) Parse rotation_delta
        # ------------------------------------------------------
        if rotation_delta is None:
            # If there are free axes, delta must be provided
            if len(free_axis_idx) > 0:
                raise ValueError(
                    f"rotation_delta=None but free axes exist: {free_axes}"
                )
            if expected_orientation_override is not None:
                return expected_orientation_override
            return self._get_expected_orientation(end_pos, auto_target)

        # Case A: list delta -> must be length 3
        if isinstance(rotation_delta, (list, tuple)):
            if len(rotation_delta) != 3:
                raise ValueError("rotation_delta list must have length 3.")
            delta_list = list(rotation_delta)

        # Case B: single float -> requires exactly 1 free axis
        else:
            if len(free_axis_idx) != 1:
                raise ValueError(
                    f"Single-number delta requires exactly 1 free axis, got {free_axes}"
                )
            delta_single = float(rotation_delta)
            delta_list = [0.0, 0.0, 0.0]
            free_idx = next(iter(free_axis_idx))
            delta_list[free_idx] = delta_single

        # ------------------------------------------------------
        # 3) Build local frame by expected orientation
        # ------------------------------------------------------
        exp_ori_world = expected_orientation_override
        if exp_ori_world is None:
            exp_ori_world = self._get_expected_orientation(end_pos, auto_target)
        R_exp = R.from_quat(exp_ori_world, scalar_first=True)
        R_exp_inv = R_exp.inv()

        # Current orientation in world frame
        cur_ori_world = self._robot.get_grasp_point_pose()[1]
        R_cur = R.from_quat(cur_ori_world, scalar_first=True)

        # Convert both orientations into local frame
        R_cur_local = R_exp_inv * R_cur
        R_exp_local = R_exp_inv * R_exp  # identity rotation

        cur_euler_local = R_cur_local.as_euler("XYZ", degrees=True)
        exp_euler_local = R_exp_local.as_euler("XYZ", degrees=True)

        # ------------------------------------------------------
        # 4) Compose next local Euler angles
        # ------------------------------------------------------
        next_euler_local = np.array(exp_euler_local)

        for idx in range(3):
            if idx in free_axis_idx:
                # Free axis -> use current + delta
                next_euler_local[idx] = cur_euler_local[idx] + delta_list[idx]
            else:
                # Locked axis -> use expected
                next_euler_local[idx] = exp_euler_local[idx]

        # Normalize
        next_euler_local = (next_euler_local + 180) % 360 - 180

        # ------------------------------------------------------
        # 5) Transform back to world frame
        # ------------------------------------------------------
        R_next_local = R.from_euler("XYZ", next_euler_local, degrees=True)
        R_next_world = R_exp * R_next_local

        # Logging: report reference frame, local angles, and resulting world quaternion
        self.LOGGER.info(
            "[make_next_orientation] local_frame=expected_orientation "
            "exp_world=%s cur_world=%s free_axes=%s "
            "local_exp_euler=%s local_cur_euler=%s local_next_euler=%s "
            "next_world_quat=%s",
            np.round(exp_ori_world, 4).tolist(),
            np.round(cur_ori_world, 4).tolist(),
            sorted(list(free_axis_idx)),
            np.round(exp_euler_local, 3).tolist(),
            np.round(cur_euler_local, 3).tolist(),
            np.round(next_euler_local, 3).tolist(),
            np.round(R_next_world.as_quat(scalar_first=True), 4).tolist(),
        )

        return R_next_world.as_quat(scalar_first=True)

    def _compute_direction_vec(self, next_ori: np.ndarray) -> np.ndarray:
        """Compute approach direction based on reference and target orientation."""
        if self._reference_rotation is None:
            gp_ori = self._robot.get_grasp_point_pose()[1]
            ref_rot = R.from_quat(gp_ori, scalar_first=True)
        else:
            ref_rot = self._reference_rotation
        direction_vec_0 = ref_rot.apply([1, 0, 0])
        direction_vec_1 = R.from_quat(next_ori, scalar_first=True).apply([1, 0, 0])
        direction_vec = (direction_vec_0 + direction_vec_1) / 2
        return direction_vec / np.linalg.norm(direction_vec)

    def _safe_normalize(
        self, vec: np.ndarray, eps: float | None = None
    ) -> np.ndarray | None:
        """Normalize a vector; return None if too small."""
        if eps is None:
            eps = self._DIR_EPS
        norm = np.linalg.norm(vec)
        if norm < eps:
            return None
        return vec / norm

    def _clip_place_end_pos_outside_shelf(self, end_pos: np.ndarray) -> np.ndarray:
        shelf = self._env.shelf
        if shelf is None:
            return end_pos

        shelf_origin, shelf_rot = shelf.get_axes()
        local_pos = shelf_rot.inv().apply(
            np.asarray(end_pos, dtype=float) - shelf_origin
        )
        half = np.array(
            [shelf.depth / 2, shelf.width / 2, shelf.height / 2], dtype=float
        )
        in_shelf = (
            abs(local_pos[0]) <= half[0] + self._PLACE_SHELF_X_TOL
            and abs(local_pos[1]) <= half[1]
            and -self._DIR_EPS <= local_pos[2] <= shelf.height + self._DIR_EPS
        )
        if in_shelf:
            return end_pos
        min_front = shelf.depth / 2 + self._PLACE_BACKOFF_MIN_FRONT_DISTANCE
        if local_pos[0] >= min_front:
            return end_pos

        local_pos[0] = min_front
        clipped = shelf_rot.apply(local_pos) + shelf_origin
        self.LOGGER.info(
            "[move_to_next_point] clip end_pos outside shelf: %s -> %s",
            np.round(end_pos, 4).tolist(),
            np.round(clipped, 4).tolist(),
        )
        return clipped

    def _rotation_from_forward(
        self, forward: np.ndarray, eps: float = 1e-6
    ) -> R | None:
        forward = self._safe_normalize(forward, eps)
        if forward is None:
            return None
        up_candidates = [
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
        ]
        for up in up_candidates:
            up_proj = up - np.dot(up, forward) * forward
            up_proj = self._safe_normalize(up_proj, eps)
            if up_proj is None:
                continue
            left = self._safe_normalize(np.cross(up_proj, forward), eps)
            if left is None:
                continue
            up_final = np.cross(forward, left)
            return R.from_matrix(np.column_stack([forward, left, up_final]))
        return None

    def _perturb_direction_local_yz(
        self,
        direction: np.ndarray,
        min_deg: float,
        max_deg: float,
        *,
        world_up: np.ndarray | None = None,
        min_world_up_dot: float | None = None,
        max_tries: int = 1,
    ) -> np.ndarray:
        if max_deg <= 0.0:
            return direction
        min_deg = max(0.0, float(min_deg))
        max_deg = float(max_deg)
        if max_deg < min_deg:
            min_deg, max_deg = max_deg, min_deg

        base_rot = self._rotation_from_forward(direction)
        if base_rot is None:
            return direction
        world_up_dir = None
        if world_up is not None and min_world_up_dot is not None:
            world_up_dir = self._safe_normalize(world_up, self._DIR_EPS)
        tries = max(1, int(max_tries))
        for _ in range(tries):
            theta = np.deg2rad(np.random.uniform(min_deg, max_deg))
            phi = np.random.uniform(0.0, 2.0 * np.pi)
            # Drag local +X toward a random direction in the local YZ plane.
            local_dir = np.array(
                [
                    np.cos(theta),
                    np.sin(theta) * np.cos(phi),
                    np.sin(theta) * np.sin(phi),
                ],
                dtype=float,
            )
            perturbed = base_rot.apply(local_dir)
            perturbed = self._safe_normalize(perturbed, self._DIR_EPS)
            if perturbed is None:
                continue
            if world_up_dir is not None:
                if float(np.dot(perturbed, world_up_dir)) < min_world_up_dot:
                    continue
            return perturbed
        return direction

    def _extract_roll_deg(self, ref_ori: np.ndarray, eps: float = 1e-6) -> float | None:
        ref_rot = R.from_quat(ref_ori, scalar_first=True)
        forward = ref_rot.apply([1.0, 0.0, 0.0])
        base_rot = self._rotation_from_forward(forward, eps)
        if base_rot is None:
            return None
        local_rot = base_rot.inv() * ref_rot
        return float(local_rot.as_euler("XYZ", degrees=True)[0])

    def _orientation_from_forward_keep_roll(
        self,
        forward: np.ndarray,
        roll_ref_ori: np.ndarray,
        *,
        roll_deg: float | None = None,
        eps: float = 1e-6,
    ) -> np.ndarray | None:
        base_rot = self._rotation_from_forward(forward, eps)
        if base_rot is None:
            return None
        if roll_deg is None:
            roll_deg = self._extract_roll_deg(roll_ref_ori, eps)
        if roll_deg is None:
            return None
        return (base_rot * R.from_euler("X", roll_deg, degrees=True)).as_quat(
            scalar_first=True
        )

    def _try_reorient_toward_anchor(
        self,
        anchor_pos: np.ndarray | None,
        roll_ref_ori: np.ndarray,
        *,
        max_retry: int = 5,
    ) -> bool:
        """Try to reorient to face anchor_pos (world frame)."""
        gp_pos, _ = self._robot.get_grasp_point_pose()
        if anchor_pos is None:
            cur_ori = self._robot.get_grasp_point_pose()[1]
            forward = R.from_quat(cur_ori, scalar_first=True).apply([1.0, 0.0, 0.0])
        else:
            forward = anchor_pos - gp_pos
        forward = self._safe_normalize(forward, self._DIR_EPS)
        if forward is None:
            return False

        roll_keep = self._extract_roll_deg(roll_ref_ori)
        for attempt in range(max_retry):
            perturbed = self._perturb_direction_local_yz(
                forward,
                min_deg=self._MIN_DIR_PERTURB_DEG_ANCHOR,
                max_deg=self._MAX_DIR_PERTURB_DEG_ANCHOR,
            )
            base_rot = self._rotation_from_forward(perturbed)
            if base_rot is None:
                continue
            # First try preserves current roll; later tries randomize it.
            if attempt == 0 and roll_keep is not None:
                roll_deg = roll_keep
            else:
                roll_deg = float(np.random.uniform(-180.0, 180.0))
            ori = (base_rot * R.from_euler("X", roll_deg, degrees=True)).as_quat(
                scalar_first=True
            )
            result = self._env.plan_with_grasp_point([gp_pos], [ori])
            if result[0]:
                actions = result[-1]
                snap = self._snapshot_state()
                if self._try_execute_plan(actions):
                    return True
                self._restore_state(snap)
                self._env.world.step()
        return False

    def _try_change_orientation_on_failure(
        self,
        anchor_pos: np.ndarray | None,
        roll_ref_ori: np.ndarray,
    ) -> bool:
        """Attempt a final orientation change when movement fails."""
        return self._try_reorient_toward_anchor(anchor_pos, roll_ref_ori)

    def _init_move_context(self, end_pos, rot_delta, predicted_3d):
        end_pos = np.asarray(end_pos, dtype=float)
        target_center = None
        target_name = None
        backoff_min_target_distance = None
        target_obb = None
        if self._goal_target is not None:
            target_obb = self._goal_target.get_obb()
            target_center = np.asarray(target_obb.center, dtype=float)
            target_name = self._goal_target.get_name()
            backoff_min_target_distance = (
                float(max(target_obb.half_extent)) + self._BACK_OFFSET
            )

        if self._action_type == "place" and isinstance(self._goal_target, ShelfSpace):
            end_pos = self._clip_place_end_pos_outside_shelf(end_pos)

        rot_delta_mat = None
        if rot_delta is not None:
            rot_delta_arr = np.asarray(rot_delta)
            if rot_delta_arr.shape == (3, 3):
                rot_delta_mat = rot_delta_arr

        self._ctx_end_pos = end_pos
        self._ctx_target_obb = target_obb
        self._ctx_target_center = target_center
        self._ctx_target_name = target_name
        self._ctx_backoff_min_target_distance = backoff_min_target_distance
        self._ctx_rot_delta_mat = rot_delta_mat
        self._ctx_predicted_3d = predicted_3d

    def _resolve_move_orientation(
        self, rot_delta, auto_target, in_mask, mask_anchor_pos, roll_ref_ori
    ) -> str | None:
        end_pos = self._ctx_end_pos
        target_center = self._ctx_target_center
        rot_delta_mat = self._ctx_rot_delta_mat
        predicted_3d = self._ctx_predicted_3d

        view_anchor_pos = (
            mask_anchor_pos if mask_anchor_pos is not None else target_center
        )
        anchor_pos = view_anchor_pos
        expected_override = None
        backoff_forward_dir = None
        if in_mask is True:
            if rot_delta_mat is None and not predicted_3d:
                if self._task_solver is None:
                    return "No solver to compute expected orientation."
                if self._goal_target is None:
                    return "No goal target for expected orientation."
                expected_override, backoff_forward_dir = (
                    self._get_auto_orientation_and_retreat(end_pos)
                )
                if backoff_forward_dir is not None:
                    backoff_forward_dir = self._perturb_direction_local_yz(
                        backoff_forward_dir,
                        min_deg=self._MIN_DIR_PERTURB_DEG_SOLVER,
                        max_deg=self._MAX_DIR_PERTURB_DEG_SOLVER,
                    )
                    if self._action_type == "pick":
                        # Simple rule: if world-z points downward, flip it upward.
                        if backoff_forward_dir[2] < 0.0:
                            backoff_forward_dir = backoff_forward_dir.copy()
                            backoff_forward_dir[2] = -backoff_forward_dir[2]
                            backoff_forward_dir = self._safe_normalize(
                                backoff_forward_dir, self._DIR_EPS
                            )
        elif in_mask is False and anchor_pos is not None:
            expected_override = self._orientation_from_forward_keep_roll(
                anchor_pos - end_pos, roll_ref_ori
            )
            backoff_forward_dir = end_pos - anchor_pos

        with_adjust = not predicted_3d
        execute_during_plan = not predicted_3d
        if rot_delta_mat is not None:
            gp_ori = self._robot.get_grasp_point_pose()[1]
            gp_rot = R.from_quat(gp_ori, scalar_first=True)
            next_ori = (gp_rot * R.from_matrix(rot_delta_mat)).as_quat(
                scalar_first=True
            )
            with_adjust = False
            execute_during_plan = False
        else:
            next_ori = self._make_next_orientation(
                rot_delta,
                end_pos,
                auto_target,
                expected_orientation_override=expected_override,
            )
        if next_ori is None:
            return "No next orientation"

        if rot_delta_mat is not None or predicted_3d:
            direction_vec = R.from_quat(next_ori, scalar_first=True).apply([1, 0, 0])
        else:
            direction_vec = self._compute_direction_vec(next_ori)

        self._ctx_view_anchor_pos = view_anchor_pos
        self._ctx_anchor_pos = anchor_pos
        self._ctx_expected_override = expected_override
        self._ctx_backoff_forward_dir = backoff_forward_dir
        self._ctx_next_ori = next_ori
        self._ctx_direction_vec = direction_vec
        self._ctx_with_adjust = with_adjust
        self._ctx_execute_during_plan = execute_during_plan
        return None

    def move_to_next_point(
        self,
        end_pos: np.ndarray,
        rot_delta,
        auto_target: bool = False,
        *,
        in_mask: bool | None = None,
        mask_anchor_pos: np.ndarray | None = None,
        predicted_3d: bool = False,
    ) -> tuple[bool, bool, str | None]:
        """Plan and move toward a 3D target; rollback on failure."""
        try:
            if end_pos is None:
                return False, False, "No end position"

            _, roll_ref_ori = self._robot.get_grasp_point_pose()

            self._init_move_context(end_pos, rot_delta, predicted_3d)
            err_info = self._resolve_move_orientation(
                rot_delta, auto_target, in_mask, mask_anchor_pos, roll_ref_ori
            )
            if err_info is not None:
                return False, False, err_info

            end_pos = self._ctx_end_pos
            backoff_forward_dir = self._ctx_backoff_forward_dir
            if backoff_forward_dir is not None:
                backoff_forward_dir = self._safe_normalize(
                    backoff_forward_dir, self._DIR_EPS
                )
            if backoff_forward_dir is None and (
                in_mask is True
                or (in_mask is False and self._ctx_anchor_pos is not None)
            ):
                backoff_forward_dir = -R.from_quat(
                    self._ctx_next_ori, scalar_first=True
                ).apply([1, 0, 0])
                backoff_forward_dir = self._safe_normalize(
                    backoff_forward_dir, self._DIR_EPS
                )
            if (
                backoff_forward_dir is not None
                and self._action_type == "place"
                and in_mask is True
            ):
                # Place solver returns retreat direction; backoff uses the
                # forward-after-retreat direction, so flip it here.
                backoff_forward_dir = -backoff_forward_dir

            backoff_dir_a_override = None
            if backoff_forward_dir is not None:
                backoff_dir_a_override = backoff_forward_dir

            self.LOGGER.info(
                "[move_to_next_point] in_mask=%s target=%s end_pos=%s target_center=%s "
                "mask_anchor_pos=%s use_expected_override=%s",
                in_mask,
                self._ctx_target_name,
                np.round(end_pos, 4).tolist(),
                None
                if self._ctx_target_center is None
                else np.round(self._ctx_target_center, 4).tolist(),
                None
                if mask_anchor_pos is None
                else np.round(mask_anchor_pos, 4).tolist(),
                self._ctx_expected_override is not None,
            )

            def anchor_orientation(probe_pos: np.ndarray) -> np.ndarray | None:
                forward = self._perturb_direction_local_yz(
                    self._ctx_anchor_pos - probe_pos,
                    min_deg=self._MIN_DIR_PERTURB_DEG_ANCHOR,
                    max_deg=self._MAX_DIR_PERTURB_DEG_ANCHOR,
                )
                ori = self._orientation_from_forward_keep_roll(
                    forward, roll_ref_ori
                )
                return self._ctx_next_ori if ori is None else ori

            use_anchor_ori = in_mask is False and self._ctx_anchor_pos is not None

            probe_orientation = None
            if use_anchor_ori:
                probe_orientation = anchor_orientation

            self.LOGGER.info(
                "[move_to_next_point] probe_orientation=%s",
                probe_orientation is not None,
            )

            backoff_project_origin = not (
                self._action_type == "place" and in_mask is True
            )

            probe, _, retreated, exec_fail_info = self._find_reachable_position_offset(
                end_pos=end_pos,
                next_ori=self._ctx_next_ori,
                basic_direction_vec=self._ctx_direction_vec,
                execute_during_plan=self._ctx_execute_during_plan,
                probe_orientation=probe_orientation,
                with_adjust=self._ctx_with_adjust,
                backoff_dir_a_override=backoff_dir_a_override,
                backoff_project_origin=backoff_project_origin,
                backoff_target_center=self._ctx_target_center,
                backoff_min_target_distance=self._ctx_backoff_min_target_distance,
                probe_filter_obb=self._ctx_target_obb,
            )

            if exec_fail_info is not None:
                if self._try_change_orientation_on_failure(
                    self._ctx_view_anchor_pos, self._robot.get_grasp_point_pose()[1]
                ):
                    self._has_moved = True
                    return True, False, None
                return False, True, exec_fail_info

            if probe is None:
                if self._try_change_orientation_on_failure(
                    self._ctx_view_anchor_pos, self._robot.get_grasp_point_pose()[1]
                ):
                    self._has_moved = True
                    return True, False, None
                return False, False, "No feasible plan"

            if retreated and self._try_reorient_toward_anchor(
                self._ctx_view_anchor_pos, self._robot.get_grasp_point_pose()[1]
            ):
                self._has_moved = True
                return True, retreated, None

            self._has_moved = True
            return True, retreated, None
        finally:
            self._reference_rotation = None

    def _snapshot_state(self):
        """Capture robot joints and grasped object pose for rollback."""
        snap = {"js": self._robot.get_joint_positions().copy()}
        grasped = self._env.get_grasped_object()
        if grasped is not None:
            pos, ori = grasped.prim.get_world_pose()
            snap["grasped"] = grasped
            snap["grasped_pose"] = (np.array(pos), np.array(ori))
        return snap

    def _restore_state(self, snap):
        """Restore robot joints and grasped object pose from a snapshot."""
        self._robot.set_joint_positions(snap["js"])
        grasped = snap.get("grasped")
        if grasped is not None:
            pos, ori = snap["grasped_pose"]
            grasped.prim.set_world_pose(pos, ori)
            rigid = grasped.get_rigid_prim()
            rigid.set_linear_velocity(np.zeros(3))
            rigid.set_angular_velocity(np.zeros(3))
        self._env.world.step()

    def _try_execute_plan(self, actions):
        """Execute planned actions and verify grasped-object relative pose stability."""
        grasped = self._env.get_grasped_object()
        base_rel = None
        if grasped is not None:
            gp_pos, gp_ori = self._robot.get_grasp_point_pose()
            obj_pos, _ = grasped.prim.get_world_pose()
            rel_world = np.array(obj_pos) - np.array(gp_pos)
            base_rel = R.from_quat(gp_ori, scalar_first=True).inv().apply(rel_world)

        for act in actions:
            self._env.step(act, with_obs=False)
        self._env.world.step()

        grasped_after = self._env.get_grasped_object()
        if grasped_after is None:
            return True

        gp_pos_after, gp_ori_after = self._robot.get_grasp_point_pose()
        obj_pos_after, _ = grasped_after.prim.get_world_pose()
        rel_world_after = np.array(obj_pos_after) - np.array(gp_pos_after)
        new_rel = (
            R.from_quat(gp_ori_after, scalar_first=True).inv().apply(rel_world_after)
        )

        if base_rel is None:
            return True

        self.LOGGER.info(
            "[try_execute_plan] Relative pose change: %f",
            np.linalg.norm(new_rel - base_rel),
        )
        return np.linalg.norm(new_rel - base_rel) <= 0.01

    def _find_reachable_position_offset(
        self,
        end_pos: np.ndarray,
        next_ori: np.ndarray,
        basic_direction_vec: np.ndarray,
        with_adjust: bool = True,
        execute_during_plan: bool = False,
        eps: float = 1e-6,
        probe_orientation: Callable[[np.ndarray], np.ndarray] | None = None,
        backoff_dir_weights: tuple[float, float] | None = None,
        backoff_dir_a_override: np.ndarray | None = None,
        backoff_project_origin: bool = True,
        backoff_target_center: np.ndarray | None = None,
        backoff_min_target_distance: float | None = None,
        probe_filter_obb=None,
    ) -> tuple[np.ndarray | None, Any, bool, str | None]:
        """Search for a reachable grasp-point offset near the desired end pose."""
        step_size = self._STEP_SIZE
        backoff_coarse_step = self._BACKOFF_COARSE_STEP
        backoff_fine_step = self._BACKOFF_FINE_STEP
        perturb_radius = self._PERTURB_RADIUS
        if self._action_type == "place":
            probe_axis_scale = self._PLACE_PROBE_AXIS_SCALE
        else:
            probe_axis_scale = self._PICK_PROBE_AXIS_SCALE
        if perturb_radius is None:
            perturb_radius = step_size
        if probe_axis_scale is None:
            probe_axis_scale = np.ones(3)
        random_tries = self._RANDOM_TRIES

        forward_direction = self._safe_normalize(basic_direction_vec, eps)
        if forward_direction is None:
            return None, None, False, "Invalid direction"

        exec_fail_info = None

        def execute_actions(actions, abort_on_fail: bool) -> bool:
            """Execute a plan once and rollback on failure."""
            nonlocal exec_fail_info
            snap = self._snapshot_state()
            ok = self._try_execute_plan(actions)
            if ok:
                return True
            if abort_on_fail:
                self.LOGGER.warning(
                    "Execution failed, rolling back and stopping search"
                )
            else:
                self.LOGGER.warning("Execution failed, rolling back and retrying")
            self._restore_state(snap)
            self._env.step()
            if abort_on_fail:
                exec_fail_info = "Execution failed"
            return False

        def finalize_return(probe, actions, retreated):
            """Optionally execute after planning, then package return values."""
            if exec_fail_info is not None:
                return None, None, retreated, exec_fail_info
            if probe is None:
                return None, None, retreated, None
            if not execute_during_plan:
                if not execute_actions(actions, abort_on_fail=True):
                    return None, None, retreated, exec_fail_info
            return probe, actions, retreated, None

        def make_probe(
            base_pos: np.ndarray,
            offset: float,
            direction: np.ndarray,
            with_adjust,
        ) -> np.ndarray:
            """Build a grasp-point probe offset along the approach direction."""
            p = base_pos - direction * offset
            if with_adjust:
                if self._action_type is None:
                    raise ValueError("MoveSolver action_type not set.")
                if self._action_type == "pick":
                    _, depth = self._robot.gripper_limits()
                    p += depth / 2 * direction
                else:  # place
                    pass
            return p

        def sample_sphere(base_probe, direction, radius, num_samples):
            """Sample probe positions in a local ellipsoid around the base probe."""
            # direction: must be unit vector
            v = np.random.normal(size=(num_samples, 3))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            r = np.random.uniform(0, radius, size=(num_samples, 1))
            local = v * r
            local *= probe_axis_scale
            rot = self._rotation_from_forward(direction)
            if rot is None:
                probes = base_probe + local
            else:
                probes = base_probe + rot.apply(local)
            probes = list(probes)
            if (
                self._action_type == "place"
                and probe_filter_obb is not None
                and point_to_obb(probe_filter_obb, base_probe)[0]
            ):
                probes = [
                    probe
                    for probe in probes
                    if point_to_obb(probe_filter_obb, probe)[0]
                ]
            probes.append(base_probe)
            return probes

        def resolve_ori(probe: np.ndarray, provider):
            if provider is None:
                ori = next_ori
            else:
                ori = provider(probe)
            if ori is None:
                ori = next_ori
            return ori

        def try_batch(probes: list[np.ndarray], provider):
            """Batch plan to multiple probe points and return the first success."""
            oris = [resolve_ori(p, provider) for p in probes]
            result = self._env.plan_with_grasp_point(probes, oris)
            if result[0]:
                new_ee_pos, new_ee_ori = result[2], result[3]
                gp_pos, _ = self._robot.estimate_gp_pose(new_ee_pos, new_ee_ori)
                actions = result[-1]
                if execute_during_plan and not execute_actions(
                    actions, abort_on_fail=False
                ):
                    return None, None
                return gp_pos, actions
            return None, None

        def backoff_probe_feasible(probe_center: np.ndarray) -> bool:
            if self._action_type == "pick":
                return True
            else:  # place
                if probe_filter_obb is None:
                    return True
                inside, _ = point_to_obb(probe_filter_obb, probe_center)
                if inside:
                    return True
                shelf = self._env.shelf
                if shelf is None:
                    return True
                shelf_origin, shelf_rot = shelf.get_axes()
                local_pos = shelf_rot.inv().apply(probe_center - shelf_origin)
                front_distance = local_pos[0] - shelf.depth / 2
                return front_distance >= self._PLACE_BACKOFF_MIN_FRONT_DISTANCE

        def plan_with_offset(
            base_pos: np.ndarray,
            direction: np.ndarray,
            offset: float,
            *,
            check_backoff_filter: bool = False,
        ) -> tuple[np.ndarray | None, Any]:
            """Sample around a single offset and try batch planning."""
            base_probe = make_probe(base_pos, offset, direction, with_adjust)
            if check_backoff_filter and not backoff_probe_feasible(base_probe):
                return None, None
            probes = sample_sphere(base_probe, direction, perturb_radius, random_tries)
            return try_batch(probes, probe_orientation)

        # 1) exact target
        for idx, offset in enumerate((0.0, step_size), start=1):
            probe, info = plan_with_offset(end_pos, forward_direction, offset)
            if exec_fail_info is not None:
                return None, None, False, exec_fail_info
            if probe is not None:
                self.LOGGER.info("Moving has a plan on attempt %d.", idx)
                return finalize_return(probe, info, False)

        # 2) coarse backoff
        min_off, max_off = 0.0, self._MAX_BACKOFF_DISTANCE
        backoff_origin = end_pos
        backoff_direction = forward_direction

        start_pos = self._robot.get_grasp_point_pose()[0]
        if backoff_dir_weights is None:
            back_offset = self._BACK_OFFSET
            dist = float(np.linalg.norm(end_pos - start_pos))
            if back_offset <= 0.0 or dist > 2.0 * back_offset:
                backoff_dir_weights = (1.0, 2.0)
            else:
                backoff_dir_weights = (1.0, dist / back_offset)
        # dir_b: direction from start -> end (target ray)
        dir_b = self._safe_normalize(end_pos - start_pos, eps)
        dir_a_raw = (
            backoff_dir_a_override
            if backoff_dir_a_override is not None
            else forward_direction
        )
        # dir_a: preferred backoff-forward direction (see make_probe)
        dir_a = self._safe_normalize(dir_a_raw, eps)
        blended = None
        if dir_b is not None and dir_a is not None:
            w_a, w_b = backoff_dir_weights
            # Blend toward dir_b to stay aligned with start->end
            blended = self._safe_normalize(w_a * dir_a + w_b * dir_b, eps)
        if blended is None:
            blended = dir_a if dir_a is not None else dir_b
        if blended is not None:
            backoff_direction = blended
            if backoff_project_origin:
                # Project end_pos onto the ray: start_pos + t * backoff_direction.
                to_end = end_pos - start_pos
                proj_len = float(np.dot(to_end, backoff_direction))
                backoff_origin = start_pos + backoff_direction * proj_len
                self.LOGGER.info(
                    "[backoff] projected_origin dir_a=%s dir_b=%s weights=%s "
                    "backoff_direction=%s backoff_origin=%s proj_len=%.3f",
                    None if dir_a is None else np.round(dir_a, 4).tolist(),
                    None if dir_b is None else np.round(dir_b, 4).tolist(),
                    backoff_dir_weights,
                    np.round(backoff_direction, 4).tolist(),
                    np.round(backoff_origin, 4).tolist(),
                    proj_len,
                )

        offset = min_off
        coarse_hit = None
        coarse_hit_info = None

        while offset <= max_off + eps:
            probe, info = plan_with_offset(
                backoff_origin,
                backoff_direction,
                offset,
                check_backoff_filter=True,
            )
            if exec_fail_info is not None:
                return None, None, False, exec_fail_info
            if probe is not None:
                self.LOGGER.info("Coarse success at offset=%.3f", offset)
                if execute_during_plan:
                    return finalize_return(probe, info, True)
                coarse_hit = offset
                coarse_hit_info = (probe, info)
                break
            offset += backoff_coarse_step

        if coarse_hit is None:
            self.LOGGER.info("No coarse reachable plan found.")
            return None, None, False, None

        # 3) try to move close, do not use if execute_during_plan=True
        last_good_offset = coarse_hit
        probe, info = coarse_hit_info
        offset = coarse_hit - backoff_fine_step
        fine_limit = max(min_off, coarse_hit - backoff_coarse_step)

        while offset >= fine_limit:
            p2, info2 = plan_with_offset(
                backoff_origin,
                backoff_direction,
                offset,
                check_backoff_filter=True,
            )
            if exec_fail_info is not None:
                return None, None, True, exec_fail_info
            if p2 is not None:
                last_good_offset = offset
                probe, info = p2, info2
                offset -= backoff_fine_step
            else:
                p3, info3 = plan_with_offset(
                    backoff_origin,
                    backoff_direction,
                    offset,
                    check_backoff_filter=True,
                )
                if exec_fail_info is not None:
                    return None, None, True, exec_fail_info
                if p3 is not None:
                    self.LOGGER.info("Fine adjust success near %.3f", offset)
                    last_good_offset = offset
                    probe, info = p3, info3
                    offset -= backoff_fine_step
                    continue
                else:
                    self.LOGGER.info("Fine approach failed at %.3f", offset)
                    break

        self.LOGGER.info("Final reachable offset %.3f", last_good_offset)
        return finalize_return(probe, info, True)
