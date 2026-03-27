"""Interactive task environment built on top of the study-room scene."""

from __future__ import annotations

import math
import os
import random
from typing import Any, Literal

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.app.task.semantic.shared import books_on_table
from espire.app.task.semantic.resolver import is_placeable_space
from espire.app.task.semantic.parsing import TaskInstance
from espire.app.task.semantic.constraints import parse_place_angle_constraint
from espire.app.task.solver.book_manipulation_solver import BookManipulationSolver
from espire.app.task.solver.grasp import GraspSolver, PickConstraint
from espire.app.task.solver.move import MoveSolver
from espire.app.task.solver.place import PlaceConstraint, PlaceSolver
from espire.app.task.utils import (
    encode_color_png_rgb,
    encode_depth_rawf32,
    encode_mat_f32,
)
from espire.simulation.env.core.object import (
    GroundableBox,
)
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv  # noqa: F401
from espire.simulation.utils.book import get_current_face_normal
from espire.simulation.utils.geometry.spatial_transform import (
    point_to_obb,
)
from espire.simulation.utils.visualization.draw import draw_box
from espire.simulation.utils.visualization.render import (
    build_single_label_map,
    render_segmentation_from_obs,
)
from espire.utils.logger import get_logger

try:
    from isaacsim.util.debug_draw import _debug_draw
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


# ---------------------------------------------------------------------------
#  ENVIRONMENT  -------------------------------------------------------------
# ---------------------------------------------------------------------------
ActionType = Literal["pick", "place"]
RotationType = Literal["pitch", "yaw", "roll", "none", "3d"]
TaskType = Literal["object", "position"]
Phase = Literal["GROUNDING", "EXECUTING"]
CoordinateAxis = Literal["X", "Y", "Z"]

_FLAT_TILT_DEG = 10.0
_TABLE_Z_TOL_M = 0.05


def _angle_deg(a, b) -> float:
    """Angle between two vectors in degrees (safe for zero-length inputs)."""
    na = np.linalg.norm(np.asarray(a))
    nb = np.linalg.norm(np.asarray(b))
    if na <= 0 or nb <= 0:
        return 0.0
    cos = np.dot(a, b) / (na * nb)
    return math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0))))


def _is_flat_near_table(
    env: StudyRoomEnv,
    book: Book,
    *,
    tilt_degree_threshold: float = _FLAT_TILT_DEG,
    z_tol_m: float = _TABLE_Z_TOL_M,
) -> bool:
    """Return True if a book lies flat and is within z tolerance of the table height."""
    table = env.table
    angle = _angle_deg(
        get_current_face_normal(book, BookFace.TOP_EDGE), (0.0, 0.0, 1.0)
    )
    if angle < 90.0 - tilt_degree_threshold or angle > 90.0:
        return False
    pos_z = float(book.get_world_pose()[0][2])
    return abs(pos_z - float(table.height)) <= z_tol_m


def _is_flat_laying_book(
    book: Book, *, tilt_degree_threshold: float = _FLAT_TILT_DEG
) -> bool:
    """Return True if a book's top edge normal is near-horizontal."""
    angle = _angle_deg(
        get_current_face_normal(book, BookFace.TOP_EDGE), (0.0, 0.0, 1.0)
    )
    return abs(angle - 90.0) <= tilt_degree_threshold


def filter_invalid_book_candidates(
    env: StudyRoomEnv, candidates: list[Any] | tuple[Any, ...] | Any
) -> list[Any]:
    """Filter out invalid book grounding candidates.

    Args:
        env: Study-room environment used for table and pose checks.
        candidates: Candidate object or candidate collection to filter.

    Returns:
        Candidate list with invalid flat table books removed.
    """
    if candidates is None:
        return []
    if not isinstance(candidates, (list, tuple)):
        candidates = [candidates]
    return [
        c
        for c in candidates
        if not (isinstance(c, Book) and _is_flat_near_table(env, c))
    ]


class _MoveSolverUnavailable:
    """Fallback move solver used when InteractEnv runs without a robot."""

    def set(self, **_: Any) -> None:
        """Accept solver configuration calls and ignore them."""
        return

    def move_to_next_point(
        self, *args: Any, **kwargs: Any
    ) -> tuple[bool, bool, str | None]:
        """Report that motion execution is unavailable in no-robot mode."""
        _ = args, kwargs
        return False, False, "Move solver unavailable (no robot mode)."


def filter_grounding_candidates(
    env: StudyRoomEnv,
    candidates: list[Any] | tuple[Any, ...] | Any,
    *,
    graspable_books: set[str] | None = None,
) -> list[Any]:
    """Filter grounding candidates by graspability and placeability.

    Args:
        env: Study-room environment used for geometry checks.
        candidates: Candidate object or candidate collection to filter.
        graspable_books: Optional set of book names allowed by graspability precheck.

    Returns:
        Candidate list that satisfies the current grounding constraints.
    """
    if candidates is None:
        return []
    if not isinstance(candidates, (list, tuple)):
        candidates = [candidates]
    filtered: list[Any] = []
    for c in candidates:
        if isinstance(c, Book):
            if graspable_books is not None:
                if c.name not in graspable_books:
                    continue
            elif _is_flat_near_table(env, c):
                continue
        if isinstance(c, ShelfSpace):
            if not is_placeable_space(env, c)[0]:
                continue
        filtered.append(c)
    return filtered


class InteractEnv(StudyRoomEnv):
    """Interactive study-room environment for newtemplate tasks."""

    LOGGER = get_logger(__name__)
    _action_type: ActionType
    _candidate_action_constraints: list[str]
    _action_constraint: str
    _rotation_type: RotationType | list[RotationType]
    _selected_task: dict
    _grounded: bool
    _grounding_obs: dict[str, Any] | None
    _cached_execution_depth: dict[str, np.ndarray]
    _cached_execution_seg: dict[str, dict[str, Any]]
    _cached_grounding_depth: np.ndarray
    _mask_color: tuple[str, tuple[int, int, int]]
    _candidate_target: list[GroundableBox]
    _filtered_out_candidates: list[str]
    _goal_target: GroundableBox | None
    _start_set: bool

    INIT_STEPS = 50
    _PLACE_POSE_TEMPLATE_PREFIXES = (
        "place-orientation-coarse-pose--",
        "place-orientation-fine-pose--",
    )
    _ENABLE_PLACE_POSE_RUNTIME_CHECKS = True

    def __init__(
        self,
        config: dict[str, Any],
        render_mode: str = "Mask",
        *,
        planner_port: str | int = "23458",
        allow_no_robot: bool = False,
    ):
        """Initialize environment, connect planner, and stabilize the scene."""
        super().__init__(config, with_planner=True, planner_port=str(planner_port))
        self._render_mode = render_mode
        self._action_constraint = "any"  # default constraint guard for early calls
        self._candidate_action_constraints = []
        self._place_pose_template_selected = False
        if self.robot is None:
            if not allow_no_robot:
                raise AssertionError(
                    "InteractEnv requires a robot. "
                    "For no-robot data export, pass allow_no_robot=True."
                )
            self.LOGGER.info("InteractEnv initialized without robot (no-robot mode).")
            self._move_solver = _MoveSolverUnavailable()
        else:
            self._move_solver = MoveSolver(self)
        self._move_solver.set(action_constraint=self._action_constraint)

        # waiting for stablelized env
        for _ in range(self.INIT_STEPS):
            self.world.step(render=False)

    _DEFAULT_COLOR = {
        "red": (255, 0, 0),
        "green": (0, 128, 0),
        "blue": (0, 0, 255),
        "cyan": (0, 255, 255),
        "magenta": (255, 0, 255),
        "yellow": (255, 255, 0),
        "purple": (128, 0, 128),
    }

    def _choose_mask_color(self):
        """Select an appropriate mask color that doesn't conflict with book colors.

        Analyzes the colors used by all books in the environment and selects
        a color from the default palette that isn't currently in use.

        Returns:
            tuple of (color_name, rgb_values) for the selected mask color

        Raises:
            AssertionError: If no available colors are found
        """
        used_colors = set()
        for book in books_on_table(env=self):
            used_colors |= set(book.get_colors())
        available_colors = self._DEFAULT_COLOR.keys() - used_colors
        self.LOGGER.debug("Used colors: %s", used_colors)
        self.LOGGER.debug("Available colors for mask: %s", available_colors)
        if not available_colors:
            self.LOGGER.warning("No available mask colors; falling back to red.")
            return ("red", self._DEFAULT_COLOR["red"])
        color = random.choice(list(available_colors))
        return (color.replace("_", " "), self._DEFAULT_COLOR[color])

    def setup(self, task_conf: dict, task: TaskInstance, parameters: dict) -> dict:
        """Configure environment state for a specific task instance."""
        self._cached_execution_depth = dict()
        self._cached_execution_seg = dict()
        self._goal_target = None
        self._move_solver.set(goal_target=None, task_solver=None, grounded=False)
        self._filtered_out_candidates = []

        result = {}

        if task_conf["action_key"] not in ActionType.__args__:
            raise ValueError(f"Unsupported action type: {task_conf['action']}")
        self._task = task_conf
        self._action_type = task_conf["action_key"]
        template_id = str(task_conf.get("template_id", ""))
        self._place_pose_template_selected = (
            self._action_type == "place"
            and self._is_place_pose_template_id(template_id)
        )
        self.LOGGER.info(
            "Place-pose template mode=%s template_id=%s",
            self._place_pose_template_selected,
            template_id,
        )
        self._move_solver.set(action_type=self._action_type)

        rotation = parameters["rotation_require"]
        if rotation == "any_single":
            rotation = random.choice(["pitch", "yaw", "roll"])

        RotationTypeBase = RotationType.__args__  # literal options

        if isinstance(rotation, str):
            # string must be literal之一
            if rotation not in RotationTypeBase:
                raise ValueError(f"Unsupported rotation type: {rotation}")

        elif isinstance(rotation, list):
            # list must全部来自 pitch/roll/yaw
            allowed = {"pitch", "roll", "yaw"}
            for r in rotation:
                if r not in allowed:
                    raise ValueError(f"Unsupported rotation type in list: {r}")

        else:
            raise ValueError(f"Unsupported rotation type: {rotation}")
        # XXX do we need to check if task allows this rotation?
        self._rotation_type = rotation
        self._move_solver.set(rotation_type=self._rotation_type)
        result["rotation_require"] = self._rotation_type

        if self._action_type == "pick":
            if self.get_grasped_object() is not None:
                self.LOGGER.warning("Already holding an object, dropping it first.")
                self.detach()
            constraints = task_conf["manipulation_info"]["action_constraints"]
            if isinstance(constraints, list):
                self._candidate_action_constraints = constraints
            else:
                assert isinstance(constraints, str)
                self._candidate_action_constraints = [constraints]
            if len(self._candidate_action_constraints) == 1:
                self._action_constraint = self._candidate_action_constraints[0]
            else:
                self._action_constraint = "any"
            if not self._random_initialized:
                self.LOGGER.warning("Not randomizing initial state, randomizing now.")
                self.randomize_initial_state_around("table")
        else:  # place
            if self.get_grasped_object() is None:
                self.LOGGER.warning("Not holding any object, picking one first.")
                pre_grasp_success = self._pre_grasp()
                if not pre_grasp_success:
                    self.LOGGER.error("Failed to grasp an object for placing.")
                    raise RuntimeError("Failed to grasp an object for placing.")
            constraints = task_conf["manipulation_info"]["action_constraints"]
            if isinstance(constraints, list):
                self._candidate_action_constraints = constraints
            else:
                assert isinstance(constraints, str)
                self._candidate_action_constraints = [constraints]
            if len(self._candidate_action_constraints) == 1:
                self._action_constraint = self._candidate_action_constraints[0]
            else:
                self._action_constraint = "any"
            if not self._random_initialized:
                self.LOGGER.warning("Not randomizing initial state, randomizing now.")
                self.randomize_initial_state_around("shelf")

        self._move_solver.set(action_constraint=self._action_constraint)

        task.initialize(env=self)
        raw_candidates = task.grounding_values
        if not isinstance(raw_candidates, (list, tuple)):
            raw_candidates = [raw_candidates]
        filtered_candidates = filter_grounding_candidates(self, raw_candidates)
        filtered_ids = {id(c) for c in filtered_candidates}
        removed = [c for c in raw_candidates if id(c) not in filtered_ids]
        removed_names: list[str] = []
        for c in removed:
            if hasattr(c, "get_name"):
                name = c.get_name()
            else:
                name = getattr(c, "name", None)
            if name:
                removed_names.append(str(name))
        if removed_names:
            seen = set()
            self._filtered_out_candidates = [
                n for n in removed_names if not (n in seen or seen.add(n))
            ]
        task.grounding_values = filtered_candidates
        self._candidate_target: list[GroundableBox] = filtered_candidates
        if len(self._candidate_target) == 0:
            raise RuntimeError("No candidate target available for task.")
        self._grounded = False
        self._move_solver.set(grounded=False)
        self._grounding_obs = None
        self._start_set = False

        self._mask_color = self._choose_mask_color()

        self.world.step()

        return result

    def get_filtered_out_candidates(self) -> list[str]:
        """Return grounding candidate names removed by operability filters."""
        return list(self._filtered_out_candidates)

    @classmethod
    def _is_place_pose_template_id(cls, template_id: str) -> bool:
        tid = str(template_id).strip()
        return any(tid.startswith(p) for p in cls._PLACE_POSE_TEMPLATE_PREFIXES)

    def is_place_pose_task(self) -> bool:
        """Whether current task should use place-pose specific logic."""
        return bool(self._place_pose_template_selected)

    def _should_enforce_place_pose_runtime_checks(self) -> bool:
        return bool(
            self._ENABLE_PLACE_POSE_RUNTIME_CHECKS
            and self.is_place_pose_task()
            and self._action_type == "place"
        )

    def set_action_constraint(self, constraint: str, *, sync_solver: bool = True):
        """Set pick/place constraint, resetting cached orientation."""
        if self._action_type == "pick":
            if constraint != "any" and constraint not in PickConstraint.__args__:
                raise ValueError(f"Unsupported pick constraint: {constraint}")
        else:  # place
            if constraint == "tilt":
                constraint = "tilted"
            is_place_angle = parse_place_angle_constraint(constraint) is not None
            if (
                constraint != "any"
                and (constraint not in PlaceConstraint.__args__)
                and (not is_place_angle)
            ):
                raise ValueError(f"Unsupported place constraint: {constraint}")
        self._action_constraint = constraint
        if sync_solver:
            self._move_solver.set(action_constraint=constraint)

    def _pre_grasp(self) -> bool:
        """Attempt to grasp a book from the table automatically.

        Searches for books on the table and attempts to grasp one using
        the BookManipulationSolver. This is used for place tasks where
        a book needs to be held initially.

        Returns:
            True if a book was successfully grasped, False otherwise
        """
        candidates = books_on_table()
        random.shuffle(candidates)
        success = False
        for b in candidates:
            solver = BookManipulationSolver(self, self.robot, b)
            success, actions = solver.force_solve_grasp()
            if success:
                success = self.execute_high_level_actions(actions)
                if success:
                    success = self.get_grasped_object() == b
                    if not success:
                        _, actions = self.plan_gripper(do_close=False)
                        for a in actions:
                            self.step(a)

            if success:
                break
        else:
            return False

        return success

    def execute_high_level_actions(self, high_level_actions: list[tuple]):
        """Execute a sequence of high-level actions.

        Processes and executes a list of high-level actions by calling each
        action function with its parameters and executing the resulting
        low-level actions.

        Args:
            high_level_actions: list of (action_function, parameters) tuples

        Returns:
            True if all actions executed successfully, False otherwise
        """
        for act, params in high_level_actions:
            result = act(*params)

            success, low_level_actions = result[0], result[-1]
            if not success:
                self.LOGGER.warning(
                    "Action failed: %s with params %s", act.__name__, params
                )
                continue
            if self._grasped is not None:
                self.LOGGER.debug(
                    "Before Position: %s", str(self._grasped[0].get_world_pose()[0])
                )
            for a in low_level_actions:
                self.step(a)
            if self._grasped is not None:
                self.LOGGER.debug(
                    "After Position: %s", str(self._grasped[0].get_world_pose()[0])
                )
        return True

    def draw_target(self):
        """Render the target bounding box overlay in the viewport."""
        target = self._goal_target
        if target is None:
            return
        draw = _debug_draw.acquire_debug_draw_interface()
        # Draw inner box for space and outer box for book
        inner_box = not isinstance(target, Book)
        # Use a slight inset for spaces and a slight expansion for books.
        inner_shrink = 0.001
        outer_expand = 0.001
        draw_box(
            draw,
            target.get_obb(),
            color_rgb=self._mask_color[1],
            inner_box=inner_box,
            inner_shrink=inner_shrink,
            outer_expand=outer_expand,
        )
        self.world.step()

    def build_target(self, target: GroundableBox):
        """Build and visualize the target object based on grounding results.

        Sets up the target for task execution, creates visual indicators,
        and initializes the appropriate solver for the task type.

        Args:
            pixel_r: Row coordinate of selected pixel
            pixel_c: Column coordinate of selected pixel
            target: The GroundableBox object identified as target
        """
        self._goal_target = target
        self._grounded = True
        self._move_solver.set(goal_target=target, grounded=True)

        if self._action_type == "pick":
            self.solver = GraspSolver(self)
        elif self._action_type == "place":
            self.solver = PlaceSolver(self)
        self._move_solver.set(task_solver=self.solver)

    def clear_target_drawing(self):
        """Clear all target-related visual drawings from the debug interface.

        Removes lines and points drawn to indicate target positions.
        """
        draw = _debug_draw.acquire_debug_draw_interface()
        draw.clear_lines()
        draw.clear_points()

    def get_grounding_obs(
        self, cam_name: str = "world", force: bool = True
    ) -> dict[str, Any]:
        """Get grounding observations from the base camera.

        Retrieves or caches observations from the base camera including RGB,
        depth, and semantic segmentation data for object identification.

        Args:
            force: Whether to force recapture observations instead of using cache

        Returns:
            Dictionary containing camera observations
        """
        if cam_name != "world":
            raise ValueError(
                "Grounding observations can only be captured from 'world' camera."
            )
        self.world.step()
        cam_name = self.get_world_view_name()
        obs = self.camera_manager.get_observations(
            name=[cam_name], depth=True, seg=True, parameter=True
        )[cam_name]
        if "rgba_downsampled" in obs:
            obs["rgb"] = encode_color_png_rgb(obs.pop("rgba_downsampled"))
            obs.pop("rgba", None)
        else:
            obs["rgb"] = encode_color_png_rgb(obs.pop("rgba"))
        self._cached_grounding_depth = obs["depth"]
        obs["depth"] = encode_depth_rawf32(obs["depth"])
        obs["intrinsic"] = encode_mat_f32(obs["intrinsic"])
        obs["extrinsic"] = encode_mat_f32(obs["extrinsic"])
        self._grounding_obs = obs
        return obs

    def get_execution_obs(
        self,
        cam_name: str = "world",
    ) -> dict[str, Any]:
        """Get execution observation with target mask overlay.

        Captures RGB/depth/parameter data from the specified camera and overlays
        the visual target as a semi-transparent mask. The resulting RGB image
        (masked) replaces the raw RGB output for visualization.

        Args:
            cam_name: Camera name ("world" or "ego")

        Returns:
            Dictionary containing encoded observation data (RGB, depth, intrinsics, extrinsics)
        """
        if cam_name not in ("world", "ego"):
            raise ValueError("cam_name must be either 'world' or 'ego'.")

        if cam_name == "world":
            cam_name = self.get_world_view_name()
        else:  # ego
            cam_name = self.get_ego_view_name()

        if self._goal_target is None:
            raise ValueError("No goal target for execution observation.")

        self.clear_target_drawing()
        self.draw_target()

        # --- Render target visible for mask generation ---
        self._goal_target.ensure_visible()
        self._auto_step_simulation()
        obs_vis = self.camera_manager.get_observations(
            name=[cam_name], depth=False, seg=True, parameter=False
        )[cam_name]

        # --- Render scene without target for real view ---
        self._goal_target.ensure_invisible()
        self._auto_step_simulation()
        obs_real = self.camera_manager.get_observations(
            name=[cam_name], depth=True, seg=False, parameter=True
        )[cam_name]

        # --- Generate masked overlay ---
        obs_real["segmentation"] = obs_vis["segmentation"]
        obs_real["rgba"] = render_segmentation_from_obs(
            obs_real,
            target_labels=[self._goal_target.get_name()],
            anno_mode=[self._render_mode],
            rgb_color=self._mask_color[1],
            alpha=0.3,
        )

        self._cached_execution_depth[cam_name] = obs_real["depth"].copy()
        self._cached_execution_seg[cam_name] = obs_real["segmentation"]
        # --- Encode outputs ---

        obs_real["rgb"] = encode_color_png_rgb(obs_real["rgba"])
        obs_real.pop("rgba", None)
        obs_real.pop("rgba_downsampled", None)
        obs_real["depth"] = encode_depth_rawf32(obs_real["depth"])
        obs_real["intrinsic"] = encode_mat_f32(obs_real["intrinsic"])
        obs_real["extrinsic"] = encode_mat_f32(obs_real["extrinsic"])
        obs_real["mask_color"] = self._mask_color[0]

        return obs_real

    def is_grounded(self) -> bool:
        """Return whether a grounding target has been selected."""
        return self._grounded

    def is_pixel_in_execution_mask(self, camera_name: str, row: int, col: int) -> bool:
        """Check if a pixel lies inside the latest execution target mask."""
        if self._goal_target is None:
            raise ValueError("No goal target for execution mask check.")

        if camera_name == "world":
            camera_name = self.get_world_view_name()
        elif camera_name == "ego":
            camera_name = self.get_ego_view_name()

        if camera_name not in self._cached_execution_seg:
            raise ValueError(
                f"No cached execution segmentation for camera '{camera_name}'."
            )

        segmentation = self._cached_execution_seg[camera_name]
        seg_mask = segmentation["data"]
        id_to_label = segmentation["info"]["idToLabels"]
        label_to_id = build_single_label_map(id_to_label)

        h, w = seg_mask.shape
        if not (0 <= row < h and 0 <= col < w):
            raise ValueError(f"Position {row}, {col} is out of bounds.")

        target_name = self._goal_target.get_name()
        if target_name not in label_to_id:
            self.LOGGER.warning(
                "Target label '%s' not in execution segmentation labels.", target_name
            )
            return False

        target_id = label_to_id[target_name]
        pixel_id = int(seg_mask[row, col])
        in_mask = bool(pixel_id == target_id)
        self.LOGGER.info(
            "[execution_mask] camera=%s pixel=(%d,%d) target=%s target_id=%d pixel_id=%d in_mask=%s",
            camera_name,
            row,
            col,
            target_name,
            target_id,
            pixel_id,
            in_mask,
        )
        return in_mask

    def sample_execution_mask_anchor(
        self, camera_name: str, min_margin_px: int | None = None
    ) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Sample a stable anchor point inside the execution mask."""
        if min_margin_px is None:
            min_margin_px = self._EXECUTION_MASK_MARGIN_PX

        if camera_name == "world":
            camera_name = self.get_world_view_name()
        elif camera_name == "ego":
            camera_name = self.get_ego_view_name()

        if self._goal_target is None:
            return None

        segmentation = self._cached_execution_seg.get(camera_name)
        if segmentation is None or camera_name not in self._cached_execution_depth:
            return None

        seg_mask = segmentation["data"]
        id_to_label = segmentation["info"]["idToLabels"]
        label_to_id = build_single_label_map(id_to_label)

        target_id = label_to_id.get(self._goal_target.get_name())
        if target_id is None:
            return None

        mask = (seg_mask == target_id).astype(np.uint8)
        if not np.any(mask):
            return None

        if min_margin_px > 0:
            dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            interior = dist_map >= float(min_margin_px)
            if not np.any(interior):
                interior = mask.astype(bool)
        else:
            interior = mask.astype(bool)

        coords = np.argwhere(interior)
        if coords.size == 0:
            return None

        row, col = coords[np.random.randint(0, len(coords))]
        anchor_pos, _, _ = self.get_3d_ray(camera_name, int(row), int(col))
        return anchor_pos, (int(row), int(col))

    def check_grounding(
        self, row: int, col: int
    ) -> tuple[bool, GroundableBox | None, float, float, str]:
        """Check if selected pixel coordinates correspond to a valid target.

        Evaluates whether the specified pixel position falls within the
        segmentation mask of any candidate target object. If not inside any
        target, finds the closest target and applies a pixel-distance
        tolerance for lenient grounding.

        Args:
            row: Row coordinate (y-axis) of the pixel
            col: Column coordinate (x-axis) of the pixel

        Returns:
            tuple of (is_inside, target, distance, actual_label) where:
            - is_inside: Whether pixel is inside a target mask
            - target: Closest target object or None
            - distance: Distance to closest target in pixels
            - actual_label: Label of what the pixel actually contains

        Raises:
            ValueError: If pixel coordinates are out of bounds
        """
        self.LOGGER.info(
            "Evaluating grounding... (tolerance=%dpx)",
            self._GROUNDING_DISTANCE_TOLERANCE_PX,
        )
        candidates = self._candidate_target

        for candidate in candidates:
            if isinstance(candidate, GroundableBox):
                candidate.ensure_visible()
        self._auto_step_simulation()  # Ensure the scene is updated
        self.get_grounding_obs(force=True)

        for candidate in candidates:
            if isinstance(candidate, GroundableBox):
                candidate.ensure_invisible()
        self._auto_step_simulation()

        segmentation = self._grounding_obs["segmentation"]
        seg_mask = segmentation["data"]
        id_to_label = segmentation["info"]["idToLabels"]
        label_to_id = build_single_label_map(id_to_label)

        h, w = seg_mask.shape
        if not (0 <= row < h and 0 <= col < w):
            raise ValueError(f"Position {row}, {col} is out of bounds.")

        actual_label = id_to_label.get(str(seg_mask[row, col]))

        end_pos, _, _ = self.get_3d_ray(
            self.get_world_view_name(), row, col, using_grounding=True
        )
        t3d_min_dist = float("inf")
        for candidate in candidates:
            _, dist = point_to_obb(candidate.get_obb(), end_pos)
            if dist < t3d_min_dist:
                t3d_min_dist = dist

        pixel_min_dist = float("inf")
        pixel_closest_target = None
        closest_coord = None  # Record coordinates of nearest point

        for candidate in candidates:
            target = candidate.name

            if target not in label_to_id:
                self.LOGGER.warning(
                    "Target label '%s' not in segmentation labels.", target
                )
                continue

            target_id = label_to_id[target]
            mask = (seg_mask == target_id).astype(np.uint8)

            if mask[row, col] == 1:
                self.LOGGER.info(
                    "[INFO] Position (x=%s, y=%s) is inside target '%s'",
                    col,
                    row,
                    target,
                )
                return True, candidate, 0.0, float(t3d_min_dist), target

            # compute distance to nearest mask point
            dist_map = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
            distance = float(dist_map[row, col])
            if distance < pixel_min_dist:
                pixel_min_dist = distance
                pixel_closest_target = candidate

                # Record the point closest to (row, col) in current candidate
                # Find positions with distance 0 (i.e., nearest points in mask)
                nearest_points = np.argwhere(dist_map == 0)
                if len(nearest_points) > 0:
                    # Find the one closest to (row, col) among nearest points
                    dists = np.linalg.norm(
                        nearest_points - np.array([row, col]), axis=1
                    )
                    closest_coord = nearest_points[np.argmin(dists)][
                        ::-1
                    ]  # Convert to (x_col, y_row)

        if pixel_closest_target is not None and closest_coord is not None:
            x_col, y_row = closest_coord
            self.LOGGER.info(
                "[INFO] Position not in target '%s'. Closest target: '%s', "
                "distance: %.2f px at pixel (x=%s, y=%s)",
                pixel_closest_target.name,
                pixel_closest_target.name,
                pixel_min_dist,
                x_col,
                y_row,
            )
            if actual_label is not None:
                self.LOGGER.info(
                    "[INFO] Pixel (x=%s, y=%s) actually belongs to: '%s'",
                    col,
                    row,
                    actual_label,
                )
            else:
                pixel_id = seg_mask[row, col]
                self.LOGGER.info(
                    "[INFO] Pixel (x=%s, y=%s) has label ID %s, but no matching label.",
                    col,
                    row,
                    pixel_id,
                )

        else:
            self.LOGGER.warning("No valid candidates found in segmentation map.")

        if pixel_closest_target is not None and pixel_min_dist <= float(
            self._GROUNDING_DISTANCE_TOLERANCE_PX
        ):
            self.LOGGER.info(
                "[INFO] Within grounding tolerance (distance %.2f px).",
                pixel_min_dist,
            )
            return (
                True,
                pixel_closest_target,
                float(pixel_min_dist),
                float(t3d_min_dist),
                str(actual_label),
            )

        return (
            False,
            pixel_closest_target,
            float(pixel_min_dist),
            float(t3d_min_dist),
            str(actual_label),
        )

    def check_grounding_fast(
        self, row: int, col: int
    ) -> tuple[bool, GroundableBox | None, float, float, str]:
        """Fast grounding check using a single distance transform and tolerance."""
        self.LOGGER.info(
            "Evaluating grounding (fast version)... (tolerance=%dpx)",
            self._GROUNDING_DISTANCE_TOLERANCE_PX,
        )
        candidates = self._candidate_target

        for candidate in candidates:
            if isinstance(candidate, GroundableBox):
                candidate.ensure_visible()
        self._auto_step_simulation()
        self.get_grounding_obs(force=True)

        for candidate in candidates:
            if isinstance(candidate, GroundableBox):
                candidate.ensure_invisible()
        self._auto_step_simulation()

        segmentation = self._grounding_obs["segmentation"]
        seg_mask = segmentation["data"]
        id_to_label = segmentation["info"]["idToLabels"]
        label_to_id = build_single_label_map(id_to_label)

        h, w = seg_mask.shape
        if not (0 <= row < h and 0 <= col < w):
            raise ValueError(f"Position ({row}, {col}) is out of bounds.")

        end_pos, _, _ = self.get_3d_ray(
            self.get_world_view_name(), row, col, using_grounding=True
        )
        t3d_min_dist = float("inf")
        for candidate in candidates:
            _, dist = point_to_obb(candidate.get_obb(), end_pos)
            if dist < t3d_min_dist:
                t3d_min_dist = dist

        merged_mask = np.zeros_like(seg_mask, dtype=np.uint8)
        valid_candidates = []
        for candidate in candidates:
            target_id = label_to_id.get(candidate.name)
            if target_id is None:
                self.LOGGER.warning(
                    "Target '%s' not found in segmentation labels.", candidate.name
                )
                continue
            merged_mask[seg_mask == target_id] = 1
            valid_candidates.append(candidate)

        actual_label = id_to_label.get(str(seg_mask[row, col]))

        if not np.any(merged_mask):
            self.LOGGER.warning("No valid candidate regions found in segmentation.")
            return False, None, float("inf"), float(t3d_min_dist), str(actual_label)

        if merged_mask[row, col] == 1:
            label_name = id_to_label.get(str(seg_mask[row, col]))
            target = next((c for c in valid_candidates if c.name == label_name), None)
            self.LOGGER.info(
                "[INSIDE] Pixel (%s, %s) is inside target '%s'",
                col,
                row,
                label_name,
            )
            return True, target, 0.0, float(t3d_min_dist), str(label_name)

        dist_map, label_map = cv2.distanceTransformWithLabels(
            1 - merged_mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        distance = float(dist_map[row, col])
        nearest_label_idx = int(label_map[row, col])

        if nearest_label_idx <= 0:
            self.LOGGER.warning(
                "No nearest label found; likely background-only segmentation."
            )
            return False, None, distance, float(t3d_min_dist), str(actual_label)

        zero_flat = np.flatnonzero(merged_mask == 1)
        if nearest_label_idx - 1 >= len(zero_flat):
            self.LOGGER.warning("Nearest label index out of range.")
            return False, None, distance, float(t3d_min_dist), str(actual_label)
        flat_idx = zero_flat[nearest_label_idx - 1]
        nearest_row, nearest_col = np.unravel_index(flat_idx, merged_mask.shape)

        nearest_label = id_to_label.get(str(seg_mask[nearest_row, nearest_col]))
        nearest_target = next(
            (c for c in valid_candidates if c.name == nearest_label), None
        )

        self.LOGGER.info(
            "[NEAREST] Pixel (%s, %s) not inside any target. Closest target: '%s', "
            "distance = %.2fpx at (%s, %s). Actual label: '%s'",
            col,
            row,
            nearest_label,
            distance,
            nearest_col,
            nearest_row,
            actual_label,
        )

        if distance <= float(self._GROUNDING_DISTANCE_TOLERANCE_PX):
            self.LOGGER.info(
                "[INFO] Within grounding tolerance (distance %.2f px).", distance
            )
            return (
                True,
                nearest_target,
                distance,
                float(t3d_min_dist),
                str(actual_label),
            )

        return (
            False,
            nearest_target,
            distance,
            float(t3d_min_dist),
            str(actual_label),
        )

    # TODO: plumb preferred_label through server/API when needed.
    def skip_grounding(self, preferred_label: str | None = None) -> str:
        """Skip the grounding phase but ensure target visibility.

        Instead of blindly selecting a random candidate, this method renders
        a segmentation view and only selects candidates that are actually
        visible from the camera. If preferred_label is provided and visible,
        it is selected directly.
        """
        self.LOGGER.info("Skipping grounding with visibility filtering...")

        # --- Step 1: Make all candidates visible temporarily ---
        for candidate in self._candidate_target:
            if isinstance(candidate, GroundableBox):
                candidate.ensure_visible()
        self._auto_step_simulation()

        # --- Step 2: Capture grounding observation with segmentation ---
        obs = self.get_grounding_obs(force=True)
        seg_mask = obs["segmentation"]["data"]
        id_to_label = obs["segmentation"]["info"]["idToLabels"]
        label_to_id = build_single_label_map(id_to_label)

        # --- Step 3: Check which candidates are visible in segmentation ---
        visible_candidates = []
        for candidate in self._candidate_target:
            target_name = candidate.name
            if target_name not in label_to_id:
                self.LOGGER.info(
                    "Candidate '%s' not found in segmentation.", target_name
                )
                continue
            target_id = label_to_id[target_name]
            mask = seg_mask == target_id
            if np.any(mask):
                visible_candidates.append(candidate)

        non_flat_visible_candidates = [
            c
            for c in visible_candidates
            if not (isinstance(c, Book) and _is_flat_laying_book(c))
        ]

        # optional: honor preferred label if it is visible
        chosen_candidate = None
        if preferred_label is not None:
            preferred = next(
                (c for c in self._candidate_target if c.name == preferred_label), None
            )
            if preferred is None:
                self.LOGGER.info(
                    "Preferred candidate '%s' not in candidate list.",
                    preferred_label,
                )
            elif preferred_label not in label_to_id:
                self.LOGGER.info(
                    "Preferred candidate '%s' not visible in segmentation.",
                    preferred_label,
                )
            else:
                target_id = label_to_id[preferred_label]
                if np.any(seg_mask == target_id):
                    if isinstance(preferred, Book) and _is_flat_laying_book(preferred):
                        if non_flat_visible_candidates:
                            self.LOGGER.info(
                                "Preferred candidate '%s' is flat-lying; "
                                "using non-flat alternatives.",
                                preferred_label,
                            )
                        else:
                            chosen_candidate = preferred
                    else:
                        chosen_candidate = preferred
                else:
                    self.LOGGER.info(
                        "Preferred candidate '%s' has no visible mask.",
                        preferred_label,
                    )

        # --- Step 4: Revert visibility state for fairness ---
        for candidate in self._candidate_target:
            if isinstance(candidate, GroundableBox):
                candidate.ensure_invisible()
        self._auto_step_simulation()

        # --- Step 5: Choose target ---
        if chosen_candidate is None:
            had_visible_candidates = bool(visible_candidates)
            if not visible_candidates:
                self.LOGGER.warning(
                    "No visible candidates detected in current camera view. "
                    "Falling back to full candidate list."
                )
                visible_candidates = self._candidate_target

            non_flat_candidates = [
                c
                for c in visible_candidates
                if not (isinstance(c, Book) and _is_flat_laying_book(c))
            ]
            if non_flat_candidates:
                visible_candidates = non_flat_candidates

            target = random.choice(visible_candidates)
            source = "visible" if had_visible_candidates else "fallback"
            self.LOGGER.info("Randomly selected %s target: %s", source, target.name)
        else:
            target = chosen_candidate
            self.LOGGER.info(
                "Selected preferred visible target: %s", chosen_candidate.name
            )

        # --- Step 6: Build and mark grounded target ---
        self.build_target(target)
        return target.get_name()

    def make_init_orientation(self):
        """Generate a random starting gripper orientation."""
        euler_deg = np.array(
            [
                random.uniform(-45, 45),
                random.uniform(-45, 45),
                random.uniform(-45, 45),
            ]
        )
        quat = R.from_euler("XYZ", euler_deg, degrees=True).as_quat(scalar_first=True)

        return quat

    _DEPTH_LIMIT = min(StudyRoomEnv._ROOM_SPAN_X, StudyRoomEnv._ROOM_SPAN_Y) * 0.5
    _DELTA_THRESHOLD = 0.1
    _EXECUTION_MASK_MARGIN_PX = 3
    _GROUNDING_DISTANCE_TOLERANCE_PX = 3

    def get_3d_ray(self, camera_name, pixel_r, pixel_c, using_grounding=False):
        """Back-project a pixel to a 3D point and ray direction."""
        camera = self.camera_manager.get_camera(camera_name)
        start_pos = self.robot.get_grasp_point_pose()[0]  # camera.get_world_pose()[0]
        points_2d = np.array([[pixel_c, pixel_r]])
        if using_grounding:
            depth = np.array(self._cached_grounding_depth[pixel_r, pixel_c])
        else:
            depth = np.array(
                self._cached_execution_depth[camera_name][pixel_r, pixel_c]
            )
        if depth > self._DEPTH_LIMIT:
            self.LOGGER.info(
                "Depth at %s, %s is too large, limit to %s",
                pixel_r,
                pixel_c,
                self._DEPTH_LIMIT,
            )
            depth = self._DEPTH_LIMIT
        # Only one pos
        end_pos = camera.get_world_points_from_image_coords(points_2d, depth).ravel()

        direction_vec = end_pos - start_pos
        direction_vec = direction_vec / np.linalg.norm(direction_vec)

        self.LOGGER.debug(
            "Point %s, %s, Ray: %s -> %s", pixel_r, pixel_c, start_pos, end_pos
        )

        return end_pos, direction_vec, depth

    def to_next_pose_pixel(
        self,
        camera_name,
        pixel_r,
        pixel_c,
        rot_delta,
        distance=None,
        auto_target: bool = False,
        in_mask: bool | None = None,
    ) -> tuple[bool, bool, str | None]:
        """Plan and move toward a pixel target; rollback on failure."""
        self._start_set = True

        # ---------------------------
        # 1. Ray cast
        # ---------------------------
        end_pos, _, depth = self.get_3d_ray(camera_name, pixel_r, pixel_c)
        if end_pos is None:
            return False, False, "No end position"

        if in_mask is None:
            in_mask = self.is_pixel_in_execution_mask(camera_name, pixel_r, pixel_c)

        if distance is not None:
            depth = min(depth, distance)

        mask_anchor_pos = None
        if in_mask is False:
            anchor = self.sample_execution_mask_anchor(camera_name)
            if anchor is not None:
                mask_anchor_pos = anchor[0]

        if camera_name == self.get_world_view_name():
            ref_rot = self.camera_manager.get_camera_axes(camera_name)[1]
        else:
            ref_rot = None
        self._move_solver.set(reference_rotation=ref_rot)

        rot_delta = self._normalize_move_rotation_delta(rot_delta)

        return self.to_next_pose_point(
            end_pos=end_pos,
            rot_delta=rot_delta,
            auto_target=auto_target,
            in_mask=in_mask,
            mask_anchor_pos=mask_anchor_pos,
        )

    def _normalize_move_rotation_delta(self, rot_delta):
        """Normalize protocol rotation_delta [pitch, yaw, roll] to solver format."""
        rotation_type = self._rotation_type
        if rotation_type in (None, "none", "3d"):
            return None

        if rot_delta is None:
            raise ValueError("rotation_delta is required for selected rotation axes")
        if not isinstance(rot_delta, list) or len(rot_delta) != 3:
            raise ValueError("rotation_delta must be a list [pitch, yaw, roll]")

        user_values = {
            "pitch": rot_delta[0],
            "yaw": rot_delta[1],
            "roll": rot_delta[2],
        }

        selected_axes = [rotation_type] if isinstance(rotation_type, str) else list(rotation_type)
        parsed: dict[str, float] = {}
        for axis in selected_axes:
            if axis not in ("pitch", "yaw", "roll"):
                continue
            value = user_values.get(axis)
            if value is None:
                raise ValueError(f"rotation_delta for selected axis '{axis}' is required")
            parsed[axis] = float(value)

        if len(parsed) == 0:
            return None
        if len(parsed) == 1:
            return next(iter(parsed.values()))

        # MoveSolver expects [roll, pitch, yaw] when list is provided.
        return [parsed.get("roll", 0.0), parsed.get("pitch", 0.0), parsed.get("yaw", 0.0)]

    def to_next_pose_point(
        self,
        end_pos: np.ndarray,
        rot_delta,
        auto_target: bool = False,
        in_mask: bool | None = None,
        mask_anchor_pos: np.ndarray | None = None,
    ) -> tuple[bool, bool, str | None]:
        """Plan and move toward a 3D target point."""
        self._start_set = True
        if auto_target:
            self.set_action_constraint("any", sync_solver=False)
        return self._move_solver.move_to_next_point(
            end_pos=end_pos,
            rot_delta=rot_delta,
            auto_target=auto_target,
            in_mask=in_mask,
            mask_anchor_pos=mask_anchor_pos,
        )

    def check_pose(self, *, require_pose: bool | None = None):
        """Check whether the current pose satisfies the region constraint."""
        self.world.step(render=False)
        self.world.step(render=False)
        if (
            self._action_type == "place"
            and isinstance(self.solver, PlaceSolver)
        ):
            if require_pose is None:
                require_pose = self._should_enforce_place_pose_runtime_checks()
            return self.solver.is_in_region(
                self._goal_target,
                self._candidate_action_constraints,
                require_pose=bool(require_pose),
            )
        return self.solver.is_in_region(self._goal_target, self._candidate_action_constraints)

    def try_to_finish_task(self, *, require_pose: bool | None = None):
        """Run the solver to complete the task from the current pose."""
        if (
            self._action_type == "place"
            and isinstance(self.solver, PlaceSolver)
        ):
            if require_pose is None:
                require_pose = self._should_enforce_place_pose_runtime_checks()
            solved, actions = self.solver.solve(
                self._goal_target,
                self._candidate_action_constraints,
                require_pose=bool(require_pose),
            )
        else:
            solved, actions = self.solver.solve(
                self._goal_target, self._candidate_action_constraints
            )
        if solved:
            self.execute_high_level_actions(actions)
            for _ in range(30):
                self.world.step(render=False)
            self._auto_step_simulation()

            return True
        return False

    def set_start_pose(self):
        """Mark the beginning of execution; raises if already set."""
        if self._start_set:
            raise ValueError("Start pose already set.")
        self._start_set = True

    def estimate(self) -> dict:
        """Estimate current task status and robot pose diagnostics."""
        info = None
        try:
            if (self._goal_target is not None) and (
                self._action_constraint is not None
            ):
                return self._normalize_estimate_output(
                    self.solver.estimate(self._goal_target, self._action_constraint)
                )
        except Exception as e:
            self.LOGGER.info("Failed to estimate result: %s", e)
            info = str(e)
        gp_pos, gp_ori = self.robot.get_grasp_point_pose()
        ee_pos, ee_ori = self.robot.end_effector.get_world_pose()
        js = self.robot.get_joint_positions()

        return {
            "wrapped_ee_pos": gp_pos.tolist(),
            "wrapped_ee_ori": gp_ori.tolist(),
            "wrapped_robot_ee_pos": gp_pos.tolist(),
            "wrapped_robot_ee_ori": gp_ori.tolist(),
            "ee_pos_for_curobo": ee_pos.tolist(),
            "ee_ori_for_curobo": ee_ori.tolist(),
            "robot_js": js.tolist(),
            "distance": None,
            "delta_deg": None,
            "info": info,
        }

    @staticmethod
    def _normalize_estimate_output(estimate: dict) -> dict:
        """Unify estimate naming with env_state pose keys."""
        if not isinstance(estimate, dict):
            return {}
        out = dict(estimate)

        if "wrapped_ee_pos" not in out:
            if "wrapped_robot_ee_pos" in out:
                out["wrapped_ee_pos"] = out["wrapped_robot_ee_pos"]
            elif "robot_ee_pos" in out:
                out["wrapped_ee_pos"] = out["robot_ee_pos"]

        if "wrapped_ee_ori" not in out:
            if "wrapped_robot_ee_ori" in out:
                out["wrapped_ee_ori"] = out["wrapped_robot_ee_ori"]
            elif "robot_ee_ori" in out:
                out["wrapped_ee_ori"] = out["robot_ee_ori"]

        if "wrapped_robot_ee_pos" not in out and "wrapped_ee_pos" in out:
            out["wrapped_robot_ee_pos"] = out["wrapped_ee_pos"]
        if "wrapped_robot_ee_ori" not in out and "wrapped_ee_ori" in out:
            out["wrapped_robot_ee_ori"] = out["wrapped_ee_ori"]
        out.pop("robot_ee_pos", None)
        out.pop("robot_ee_ori", None)

        return out

    def get_world_info(self):
        """Export a snapshot of the world, robot poses, and configuration."""
        gp_pos, gp_ori = self.robot.get_grasp_point_pose()
        ee_pos, ee_ori = self.robot.end_effector.get_world_pose()
        js = self.robot.get_joint_positions()

        status = {
            "robot_config": self._robot_config,
            "world_info": self.export_world_state_dict(),
            "wrapped_ee_pos": gp_pos.tolist(),
            "wrapped_ee_ori": gp_ori.tolist(),
            "wrapped_robot_ee_pos": gp_pos.tolist(),
            "wrapped_robot_ee_ori": gp_ori.tolist(),
            "ee_pos_for_curobo": ee_pos.tolist(),
            "ee_ori_for_curobo": ee_ori.tolist(),
            "robot_js": js.tolist(),
        }

        return status
