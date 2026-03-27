"""Task generation pipeline for scenes, templates, and environment checks."""

import copy
import json
import random
import traceback
from pathlib import Path

import cv2
import hydra
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R

from espire.app.task.env import InteractEnv, filter_grounding_candidates
from espire.app.task.semantic.parsing import (
    TaskGraph,
    SymbolTable,
    TaskInstance,
)
from espire.app.task.semantic.resolver import (
    books_on_table,
    is_placeable_space,
    split_spaces,
)
from espire.app.task.utils import capture_split_state
from espire.app.task.solver.grasp import GraspSolver
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.book import Book
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.book import get_facing_depth
from espire.simulation.utils.visualization.render import build_single_label_map
from espire.utils.logger import get_logger
from espire.utils.path import get_generated_config_path, prepare_scene_tmp

LOGGER = get_logger(__name__)


def save_camera_view(env: StudyRoomEnv, view_name: str, output_path: str):
    """Capture and save one camera view as an image file.

    Args:
        env: Study-room environment that owns the camera manager.
        view_name: Camera view name to capture.
        output_path: Output path prefix without the ``.png`` suffix.
    """
    obs = env.camera_manager.get_observations([view_name])
    rgba = obs[view_name]["rgba"]
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    cv2.imwrite(f"{output_path}.png", bgr)
    LOGGER.info("Saved %s view -> %s.png", view_name, output_path)


class TaskGenerator:
    """Low-level task generation on a single scene for a specific template variant."""

    LIMIT = 50
    BOOK_VISIBLE_RATIO = 0.20
    DECO_VISIBLE_RATIO = 0.20
    SHELF_ASIDE_DECO_MIN_WIDTH_RATIO = 0.05
    ROBOT_VISIBLE_RATIO_MAX = 0.10
    PLACE_GRASP_VISIBLE_RATIO = 0.50
    ROBOT_BASELINK_EE_MIN_Z_DIFF = 0.50

    def __init__(
        self,
        constant_map: dict[str, list[str]] | None = None,
        *,
        scene_root: Path | None = None,
        place_grasp_setup: str = "set",
    ):
        """Initialize the generator with optional constant bindings for templates."""
        self.constant_map = constant_map or {}
        self._graspable_by_scene = self._load_graspable_annotations(scene_root)
        self._place_grasp_setup = place_grasp_setup

    def _set_visibility(self, objs: list[UsdObject], visible: bool) -> None:
        try:
            from isaacsim.core.utils.prims import get_prim_at_path
            from pxr import UsdGeom
        except Exception as exc:
            LOGGER.warning("Visibility update skipped (missing deps): %s", exc)
            return

        token = UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
        for obj in objs:
            if obj is None:
                continue
            prim = None
            prim_obj = getattr(obj, "prim", None)
            if prim_obj is not None:
                prim = getattr(prim_obj, "prim", None) or prim_obj
            if prim is None:
                prim_path = getattr(obj, "prim_path", None)
                if prim_path:
                    prim = get_prim_at_path(prim_path)
            if prim is None or (hasattr(prim, "IsValid") and not prim.IsValid()):
                LOGGER.warning("Visibility update failed (no prim): %s", getattr(obj, "name", obj))
                continue
            imageable = UsdGeom.Imageable(prim)
            if not imageable:
                LOGGER.warning("Visibility update skipped (not imageable): %s", prim.GetPath())
                continue
            try:
                imageable.GetVisibilityAttr().Set(token)
            except Exception as exc:
                LOGGER.warning(
                    "Visibility update failed for %s (visible=%s): %s",
                    prim.GetPath(),
                    visible,
                    exc,
                )

    def _flush_world_view(self, env: InteractEnv, steps: int = 2) -> None:
        cam_name = env.get_world_view_name()
        camera = env.camera_manager.get_camera(cam_name)
        for _ in range(max(steps, 0)):
            env.world.step(render=True)
            _ = camera.get_current_frame()

    def _capture_segmentation_with_hidden(
        self, env: InteractEnv, hidden: list[UsdObject]
    ):
        if not hidden:
            return self._capture_segmentation(env)
        self._set_visibility(hidden, visible=False)
        self._flush_world_view(env)
        try:
            return self._capture_segmentation(env)
        finally:
            self._set_visibility(hidden, visible=True)
            self._flush_world_view(env)

    def _capture_segmentation(self, env: InteractEnv):
        cam_name = env.get_world_view_name()
        obs = env.camera_manager.get_observations(
            name=[cam_name], depth=False, seg=True, parameter=False
        )[cam_name]
        segmentation = obs["segmentation"]
        seg_mask = segmentation["data"]
        id_to_label = segmentation["info"]["idToLabels"]
        return seg_mask, build_single_label_map(id_to_label)

    def _unique_objs(self, objs: list[UsdObject]) -> list[UsdObject]:
        seen = set()
        unique = []
        for obj in objs:
            if obj is None:
                continue
            obj_id = id(obj)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            unique.append(obj)
        return unique

    def _compute_pick_baseline_area(
        self, env: InteractEnv, targets: list[UsdObject]
    ) -> dict[str, int]:
        occluders: list[UsdObject] = []
        robot = env.get_object("robot")
        if robot is not None:
            occluders.append(robot)
        table_books = books_on_table(env=env)
        occluders.extend(table_books)
        for obj_name, obj in env._objects.items():
            if "bookend" in obj_name.lower():
                occluders.append(obj)
        occluders = self._unique_objs(occluders)

        baseline_area: dict[str, int] = {}
        for target in targets:
            hidden = [obj for obj in occluders if obj is not target]
            self._set_visibility(hidden, visible=False)
            self._flush_world_view(env)
            seg_mask, label_to_id = self._capture_segmentation(env)
            target_id = label_to_id.get(target.name)
            if target_id is None:
                baseline_area[target.name] = 0
            else:
                baseline_area[target.name] = int(
                    np.count_nonzero(seg_mask == target_id)
                )
            self._set_visibility(hidden, visible=True)
            self._flush_world_view(env)
        return baseline_area

    def _count_segmentation_pixels(
        self, seg_mask: np.ndarray, label_to_id: dict[str, int], label: str
    ) -> int:
        target_id = label_to_id.get(label)
        if target_id is None:
            return 0
        return int(np.count_nonzero(seg_mask == target_id))

    def _check_robot_visibility_ratio(
        self,
        robot: UsdObject,
        seg_mask: np.ndarray,
        label_to_id: dict[str, int],
    ) -> tuple[bool, list[str]]:
        failure_reasons: list[str] = []
        robot_area = self._count_segmentation_pixels(
            seg_mask, label_to_id, robot.name
        )
        if robot_area <= 0:
            return True, failure_reasons
        total_area = int(seg_mask.shape[0] * seg_mask.shape[1])
        if total_area <= 0:
            failure_reasons.append("Invalid segmentation size for robot ratio check")
            return False, failure_reasons
        ratio = robot_area / total_area
        if ratio > self.ROBOT_VISIBLE_RATIO_MAX:
            failure_reasons.append(
                (
                    "Robot visible ratio too large: %.2f (max %.2f; "
                    "%s px / %s px)"
                )
                % (ratio, self.ROBOT_VISIBLE_RATIO_MAX, robot_area, total_area)
            )
            return False, failure_reasons
        return True, failure_reasons

    def _check_robot_coordinate_hack(
        self,
        robot: UsdObject,
    ) -> tuple[bool, list[str]]:
        """HACK: if /base_link_z (or /baselink_z) exists, keep it >=50cm below EE."""
        failure_reasons: list[str] = []
        try:
            from isaacsim.core.utils.prims import get_prim_at_path
            from pxr import Usd, UsdGeom
        except Exception:
            return True, failure_reasons

        end_effector = getattr(robot, "end_effector", None)
        if end_effector is None:
            return True, failure_reasons
        ee_pose = end_effector.get_world_pose()
        if ee_pose is None or len(ee_pose) == 0:
            return True, failure_reasons
        ee_pos = ee_pose[0]
        ee_z = float(ee_pos[2])

        robot_prim_path = getattr(robot, "prim_path", None)
        if not robot_prim_path:
            return True, failure_reasons
        robot_prim = get_prim_at_path(robot_prim_path)
        if robot_prim is None or (
            hasattr(robot_prim, "IsValid") and not robot_prim.IsValid()
        ):
            return True, failure_reasons

        baselink_z_prim = None
        for prim in Usd.PrimRange(robot_prim):
            if not prim or not prim.IsValid():
                continue
            if prim.GetName() in {"base_link_z", "baselink_z"}:
                baselink_z_prim = prim
                break
        if baselink_z_prim is None:
            return True, failure_reasons

        base_xf = UsdGeom.Xformable(baselink_z_prim)
        if not base_xf:
            return True, failure_reasons
        base_mat = base_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        base_pos = base_mat.ExtractTranslation()
        base_z = float(base_pos[2])

        z_diff = ee_z - base_z
        if z_diff < self.ROBOT_BASELINK_EE_MIN_Z_DIFF:
            failure_reasons.append(
                (
                    "Robot base_link_z too close to end effector in Z: "
                    "ee_z=%.3f, base_link_z=%.3f, diff=%.3f (min %.3f)"
                )
                % (ee_z, base_z, z_diff, self.ROBOT_BASELINK_EE_MIN_Z_DIFF)
            )
            return False, failure_reasons
        return True, failure_reasons

    def _check_place_grasped_visibility_ratio(
        self,
        grasped: UsdObject,
        seg_mask_visible: np.ndarray,
        label_to_id_visible: dict[str, int],
        seg_mask_hidden: np.ndarray,
        label_to_id_hidden: dict[str, int],
    ) -> tuple[bool, list[str]]:
        failure_reasons: list[str] = []
        visible_area = self._count_segmentation_pixels(
            seg_mask_visible, label_to_id_visible, grasped.name
        )
        hidden_area = self._count_segmentation_pixels(
            seg_mask_hidden, label_to_id_hidden, grasped.name
        )
        if hidden_area <= 0:
            failure_reasons.append(
                (
                    "Grasped object '%s' has invalid hidden area: %s px"
                )
                % (grasped.name, hidden_area)
            )
            return False, failure_reasons
        ratio = visible_area / hidden_area
        if ratio < self.PLACE_GRASP_VISIBLE_RATIO:
            failure_reasons.append(
                (
                    "Grasped object '%s' visible ratio too small: %.2f "
                    "(min %.2f; %s px / %s px)"
                )
                % (
                    grasped.name,
                    ratio,
                    self.PLACE_GRASP_VISIBLE_RATIO,
                    visible_area,
                    hidden_area,
                )
            )
            return False, failure_reasons
        return True, failure_reasons

    def _check_important_objects_visibility(
        self,
        action_type: str,
        targets: list[UsdObject],
        seg_mask: np.ndarray,
        label_to_id: dict[str, int],
        baseline_area: dict[str, int],
        *,
        check_deco_ratio: bool = True,
    ) -> tuple[bool, list[str]]:
        failure_reasons: list[str] = []
        for target in targets:
            target_id = label_to_id.get(target.name)
            if target_id is None:
                failure_reasons.append(
                    f"Cannot see '{target.name}' in segmentation"
                )
                return False, failure_reasons
            visible_area = int(np.count_nonzero(seg_mask == target_id))
            if action_type == "pick":
                is_book = isinstance(target, Book)
                if not is_book and not check_deco_ratio:
                    continue
                base_area = baseline_area.get(target.name, 0)
                if base_area <= 0:
                    failure_reasons.append(
                        f"Baseline area of '{target.name}' too small: {base_area} px"
                    )
                    return False, failure_reasons
                visible_ratio = visible_area / base_area
                min_ratio = (
                    self.BOOK_VISIBLE_RATIO if is_book else self.DECO_VISIBLE_RATIO
                )
                if visible_ratio < min_ratio:
                    failure_reasons.append(
                        (
                            "Visible ratio of '%s' too small: %.2f (min %.2f; "
                            "now %s px / base %s px)"
                        )
                        % (
                            target.name,
                            visible_ratio,
                            min_ratio,
                            visible_area,
                            base_area,
                        )
                    )
                    return False, failure_reasons
            else:
                if visible_area < 20:
                    failure_reasons.append(
                        (
                            "Visible area of '%s' too small: %s px (min 20 px)"
                        )
                        % (target.name, visible_area)
                    )
                    return False, failure_reasons
        return True, failure_reasons

    def _check_shelf_aside_deco_visibility(
        self,
        env: InteractEnv,
        seg_mask: np.ndarray,
        label_to_id: dict[str, int],
        *,
        is_distant: bool,
    ) -> tuple[bool, list[str]]:
        failure_reasons: list[str] = []
        aside_deco = env.get_object("shelf_aside_deco")
        if aside_deco is None:
            failure_reasons.append("Missing shelf_aside_deco in scene")
            return False, failure_reasons

        target_id = label_to_id.get(aside_deco.name)
        if target_id is None:
            failure_reasons.append(
                f"Cannot see '{aside_deco.name}' in segmentation"
            )
            return False, failure_reasons

        mask = seg_mask == target_id
        if not np.any(mask):
            failure_reasons.append(f"No mask pixels for '{aside_deco.name}'")
            return False, failure_reasons

        if not is_distant:
            return True, failure_reasons

        size_z = getattr(aside_deco, "size_z", None)
        if size_z is None:
            failure_reasons.append(f"Missing size_z for '{aside_deco.name}'")
            return False, failure_reasons

        pos, _ = aside_deco.prim.get_world_pose()
        top_point = np.asarray(pos, dtype=float) + np.array(
            [0.0, 0.0, float(size_z)]
        )
        cam_name = env.get_world_view_name()
        camera = env.camera_manager.get_camera(cam_name)
        uv = camera.get_image_coords_from_world_points(
            np.asarray([top_point], dtype=float)
        )
        if uv is None or uv.shape[0] == 0 or not np.isfinite(uv).all():
            failure_reasons.append(
                "Top of '%s' has invalid image projection" % aside_deco.name
            )
            return False, failure_reasons

        u, v = uv[0]
        height, width = seg_mask.shape[:2]
        if u < 0 or u >= width or v < 0 or v >= height:
            failure_reasons.append(
                "Top of '%s' out of image: (%.1f, %.1f)"
                % (aside_deco.name, u, v)
            )
            return False, failure_reasons

        return True, failure_reasons

    def _make_view(
        self,
        env: InteractEnv,
        action_type: str,
        *,
        is_distant: bool = False,
        check_deco_ratio: bool = True,
    ):
        """Randomize the scene until all important objects are visible."""
        important_obj: list[UsdObject] = []
        if action_type == "pick":
            important_obj.extend(books_on_table(env=env))
            for obj_name, obj in env._objects.items():
                # HACK
                if ("table" in obj_name) and ("deco" in obj_name):
                    important_obj.append(obj)
            key = "table"
        else:  # place
            grasped = env.get_grasped_object()
            if grasped is not None:
                important_obj = [grasped]
            key = "shelf"

        last_failure_details: list[str] | None = None
        for attempt in range(1, self.LIMIT + 1):
            env.randomize_initial_state_around(key)
            env._auto_step_simulation()

            baseline_area: dict[str, int] = {}
            failure_reasons: list[str] = []
            if action_type == "pick":
                baseline_area = self._compute_pick_baseline_area(env, important_obj)

            seg_mask_visible = None
            label_to_id_visible = None
            robot_ok = True
            hidden = []
            robot = env.get_object("robot")
            if robot is not None:
                hidden = [robot]
                robot_pose_ok, robot_pose_failures = self._check_robot_coordinate_hack(
                    robot
                )
                if not robot_pose_ok:
                    robot_ok = False
                    failure_reasons.extend(robot_pose_failures)
                seg_mask_visible, label_to_id_visible = self._capture_segmentation(env)
                robot_visible_ok, robot_failures = self._check_robot_visibility_ratio(
                    robot, seg_mask_visible, label_to_id_visible
                )
                if not robot_visible_ok:
                    robot_ok = False
                    failure_reasons.extend(robot_failures)
            seg_mask, label_to_id = self._capture_segmentation_with_hidden(env, hidden)

            flag, check_failures = self._check_important_objects_visibility(
                action_type,
                important_obj,
                seg_mask,
                label_to_id,
                baseline_area,
                check_deco_ratio=check_deco_ratio,
            )
            if not robot_ok:
                flag = False
            if not flag:
                failure_reasons.extend(check_failures)

            if flag and action_type == "place" and robot is not None:
                grasped = env.get_grasped_object()
                if grasped is not None and isinstance(grasped, Book):
                    if seg_mask_visible is None or label_to_id_visible is None:
                        seg_mask_visible, label_to_id_visible = self._capture_segmentation(
                            env
                        )
                    flag, grasped_failures = self._check_place_grasped_visibility_ratio(
                        grasped,
                        seg_mask_visible,
                        label_to_id_visible,
                        seg_mask,
                        label_to_id,
                    )
                    if not flag:
                        failure_reasons.extend(grasped_failures)

            if flag and action_type == "place":
                flag, deco_failures = self._check_shelf_aside_deco_visibility(
                    env,
                    seg_mask,
                    label_to_id,
                    is_distant=is_distant,
                )
                if not flag:
                    failure_reasons.extend(deco_failures)

            if flag:
                return True
            if failure_reasons:
                last_failure_details = failure_reasons
        detail_text = "; ".join(last_failure_details) if last_failure_details else "unknown"
        LOGGER.warning(
            "Failed to make a valid view after %d attempts (action=%s). Last failure: %s",
            self.LIMIT,
            action_type,
            detail_text,
        )
        return False

    def _force_grasp_set(self, env: InteractEnv) -> bool:
        """Force the robot to grasp a random table book when pre-grasp fails."""
        books = books_on_table(env=env)
        if len(books) == 0:
            LOGGER.warning("No book on table now, skip force grasp set.")
            return False

        book = random.choice(books)
        gp_pos, gp_quat = env.robot.get_grasp_point_pose()
        gp_rot = R.from_quat(gp_quat, scalar_first=True)

        solver = GraspSolver(env)
        solver._set_pick_target(book)
        face_choice = random.choice(list(GraspSolver.CANDIDATES_GRASP_CHOICE.keys()))
        facing, up_align = random.choice(
            GraspSolver.CANDIDATES_GRASP_CHOICE[face_choice]
        )
        exp_rot = solver._build_expected_rotation(facing, up_align)
        _, cur_quat = book.prim.get_world_pose()
        cur_rot = R.from_quat(cur_quat, scalar_first=True)
        delta_rot = gp_rot * exp_rot.inv()
        new_ori = (delta_rot * cur_rot).as_quat(scalar_first=True)

        depth = get_facing_depth(book, facing)
        trans_x = depth / 2 - env.robot.gripper_border_threshold()
        if trans_x <= 0:
            trans_x = depth / 4
        trans_y = 0
        trans_z = random.uniform(-book.height / 4, book.height / 4)
        new_pos = gp_pos + gp_rot.apply(np.array([trans_x, trans_y, trans_z]))

        book.prim.set_world_pose(new_pos, new_ori)
        env.world.step(render=False)
        if not env.attach():
            LOGGER.warning("Force grasp set failed to attach any object.")
            return False
        grasped = env.get_grasped_object()
        if grasped is not book:
            if grasped is not None:
                env.detach()
            LOGGER.warning(
                "Force grasp set attached unexpected object '%s' (expected '%s').",
                getattr(grasped, "name", None),
                book.name,
            )
            return False
        return True

    def _load_graspable_annotations(self, scene_root: Path | None) -> dict[str, set[str]]:
        if scene_root is None:
            return {}
        annotations_path = Path(scene_root) / "graspable_annotations.jsonl"
        if not annotations_path.exists():
            return {}
        graspable_by_scene: dict[str, set[str]] = {}
        try:
            with open(annotations_path, "r") as f:
                for line in f:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        record = json.loads(raw)
                    except json.JSONDecodeError:
                        LOGGER.warning(
                            "Skipping invalid graspable annotation line: %s",
                            raw[:80],
                        )
                        continue
                    if record.get("ok") is False:
                        continue
                    scene = record.get("scene")
                    if not scene:
                        continue
                    graspable = record.get("graspable_books", [])
                    if isinstance(graspable, list):
                        graspable_by_scene[str(scene)] = {str(b) for b in graspable}
        except Exception:
            LOGGER.warning(
                "Failed to load graspable annotations from %s",
                annotations_path,
            )
        return graspable_by_scene

    def _get_scene_graspable_books(self, scene_path: Path) -> set[str] | None:
        if not self._graspable_by_scene:
            return None
        return self._graspable_by_scene.get(scene_path.name) or self._graspable_by_scene.get(
            scene_path.as_posix()
        )

    def _is_task_valid(
        self,
        task: TaskInstance,
        env: InteractEnv,
        split_type: str | None,
        graspable_books: set[str] | None = None,
    ) -> bool:
        """Check whether a generated task has meaningful grounding candidates."""
        candidates = task.grounding_values
        if candidates is None:
            LOGGER.info("Rejecting task %s: grounding_values is None", task.template_id)
            return False
        if not isinstance(candidates, (list, tuple)):
            candidates = [candidates]
        candidates = filter_grounding_candidates(
            env, candidates, graspable_books=graspable_books
        )
        if len(candidates) == 0:
            LOGGER.info(
                "Rejecting task %s: no valid grounding candidates", task.template_id
            )
            return False
        task.grounding_values = list(candidates)

        book_ids = {id(c) for c in candidates if isinstance(c, Book)}
        if book_ids:
            total_books = filter_grounding_candidates(
                env, books_on_table(env=env), graspable_books=graspable_books
            )
            if len(book_ids) >= len(total_books):
                LOGGER.info(
                    "Rejecting task %s: %s book candidates vs %s table books",
                    task.template_id,
                    len(book_ids),
                    len(total_books),
                )
                return False
            return True

        placeable_candidates = [c for c in candidates if isinstance(c, ShelfSpace)]
        if placeable_candidates:
            all_spaces = split_spaces(env, split_type=split_type or "direct")
            all_placeable = [s for s in all_spaces if is_placeable_space(env, s)[0]]
            if len(placeable_candidates) >= len(all_placeable):
                LOGGER.info(
                    "Rejecting task %s: %s space candidates vs %s spaces",
                    task.template_id,
                    len(placeable_candidates),
                    len(all_placeable),
                )
                return False
        return True

    def generate_for_scene(
        self, scene_path: Path, variant
    ) -> tuple[TaskInstance | None, bool]:
        """Try generating one valid task instance on a given scene.

        Returns ``(task, retryable)`` where ``retryable=True`` means the scene may be retried.
        """
        pre_grasp_ok = True
        try:
            prepare_scene_tmp(scene_path.as_posix())
            with hydra.initialize_config_dir(
                config_dir=get_generated_config_path().absolute().as_posix(),
                version_base=None,
            ):
                cfg = hydra.compose(config_name="tmp")
            cfg_dict = OmegaConf.to_container(cfg, resolve=True)

            env = InteractEnv(cfg_dict)

            action_key = variant.action_key.lower()
            is_pick = "pick" in action_key
            is_place = "place" in action_key

            label_lower = variant.label.lower()
            is_distant = "distant" in label_lower
            is_near = "near" in label_lower
            is_between = "between" in label_lower

            if is_pick:
                use_deco_ratio = is_near or is_between
                maked_view = self._make_view(
                    env,
                    "pick",
                    is_distant=is_distant,
                    check_deco_ratio=use_deco_ratio,
                )
                if not maked_view:
                    raise RuntimeError("Failed to make a valid view")
                split_type = None
            elif is_place:
                if self._place_grasp_setup == "pre_grasp":
                    pre_grasp = env._pre_grasp()
                    if not pre_grasp:
                        pre_grasp_ok = False
                        LOGGER.warning("Failed to find pre-grasp")
                elif self._place_grasp_setup == "set":
                    if not self._force_grasp_set(env):
                        pre_grasp_ok = False
                        LOGGER.warning("Failed to force grasp set")
                else:
                    raise ValueError(f"Unknown place_grasp_setup: {self._place_grasp_setup}")
                if env.get_grasped_object() is None:
                    raise RuntimeError("Failed to execute a pick task before place task")

                maked_view = self._make_view(env, "place", is_distant=is_distant)
                if not maked_view:
                    raise RuntimeError("Failed to make a valid view")

                split_type = "direct"
                if "view" in label_lower:
                    split_type = "view"
                elif "shelf" in label_lower:
                    split_type = "middle"
                split_spaces(env, split_type=split_type)
            else:
                raise RuntimeError(f"Unknown action type for variant {variant.id}: {action_key}")

            graph = TaskGraph.from_dict(
                copy.deepcopy(variant.config), variant.id, constant_map=self.constant_map
            )
            symbol_table = SymbolTable(const_map=self.constant_map, is_generation=True)
            tasks_all = list(graph.run(env=env, symbol_table=symbol_table, beam_size=10))
            if not tasks_all:
                # No tasks generated at all -> count as failure.
                return None, False

            tasks = [
                t
                for t in tasks_all
                if self._is_task_valid(
                    t,
                    env,
                    split_type=split_type,
                    graspable_books=self._get_scene_graspable_books(scene_path)
                    if is_pick
                    else None,
                )
            ]
            if not tasks:
                # Tasks exist but filtered invalid -> do not count as failure.
                return None, True

            chosen = random.choice(tasks)
            chosen.initialize(env)
            if split_type is not None:
                chosen.split_info = split_type
            split_state = capture_split_state(env, split_type=split_type)
            if split_state:
                chosen.split_state = split_state
            return chosen, False

        except Exception:
            LOGGER.warning(
                "Failed generating task for %s / %s: %s",
                scene_path,
                variant.label,
                traceback.format_exc(),
            )
            return None, not pre_grasp_ok
