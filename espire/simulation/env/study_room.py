"""Study-room scene construction and randomization helpers."""

import os
import random
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.simulation.env.core.env import BaseEnv
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.book import Book
from espire.simulation.env.object.bookend import Bookend
from espire.simulation.env.object.decoration import FixedDecoration, RigidDecoration
from espire.simulation.env.object.shelf import PANEL_THICKNESS, Shelf
from espire.simulation.env.object.table import Table
from espire.simulation.utils.asset import AssetLoader
from espire.simulation.utils.geometry.spatial_transform import from_axes_to_world
from espire.simulation.utils.shelf import ShelfBuilder
from espire.utils.logger import get_logger
from espire.utils.path import get_assets_path, get_root_path

try:
    from isaacsim.core.api.objects import FixedCuboid
    from omni.physx.scripts import utils as physx_utils
    from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics
    from pxr.UsdLux import DistantLight
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


class StudyRoomEnv(BaseEnv):
    """Specialized environment for bookshelf manipulation tasks."""

    LOGGER = get_logger("BookshelfEnv")
    _RECOVER_GRASP_REL_POS_TOL_M = 0.06
    _RECOVER_GRASP_REL_ORI_TOL_DEG = 15.0
    _RECOVER_GRASP_MAX_ATTEMPTS = 3

    def __init__(
        self,
        config: dict,
        with_planner: bool = True,
        planner_port: str = "23458",
    ):
        """Initialize the bookshelf environment.

        Sets up the environment with bookshelf, table, and books based on configuration.
        Inherits from BaseEnv and adds bookshelf-specific functionality.

        Args:
            config: Configuration dictionary containing:
                - table: Table configuration
                - bookshelf: Bookshelf layout and configuration
                - wall: Wall configuration (not implemented)
            with_planner: Whether to initialize motion planning interface
            planner_port: Port number for motion planner communication
        """
        self.shelf: Shelf | None = None
        self.books: dict[str, Book] = {}
        self._fixed_obstacles = {"cuboid": {}}

        super().__init__(config, with_planner, planner_port)
        scene_config = config["scene"]

        self._init_info = {}

        self._set_room(scene_config)
        self.world.step()

        assert "table" in scene_config
        if "table_idx" in config:
            scene_config["table"]["idx"] = config["table_idx"]
            self._init_info["table_idx"] = config["table_idx"]
        self._set_table(scene_config["table"])
        self.world.step()

        if "shelf_texture" in config:
            scene_config["bookshelf"]["texture"] = config["shelf_texture"]
            self._init_info["shelf_texture"] = config["shelf_texture"]
        self.shelf = self._set_bookshelf(scene_config["bookshelf"])
        self.world.step()

        # --- above: static init / below: dynamic init ---
        if "books" in config:
            self.set_book_from_config(config["books"])
            self.LOGGER.info("Initialized %d books from config.", len(config["books"]))

        if "decorations" in config:
            self.set_deco_from_config(config["decorations"])
            self.LOGGER.info(
                "Initialized %d decorations from config.", len(config["decorations"])
            )

        self._random_initialized = False

        assert scene_config["camera"][0]["name"] == "world_view"
        self._default_camera = "world_view"
        base_cam = self.camera_manager.get_camera(self._default_camera)
        base_pos, _ = base_cam.get_world_pose()
        self._world_view_base_pos = np.asarray(base_pos, dtype=float)
        self._world_view_base_focus = np.asarray(
            self.camera_manager._reference_focus_position[self._default_camera],
            dtype=float,
        )

        if "post_view_translation" in config:
            self._init_info["post_view_translation"] = config["post_view_translation"]
            view_translation = config["post_view_translation"]["view"]
            focus_translation = config["post_view_translation"]["focus"]
            self._set_world_view(view_translation, focus_translation)
            self._random_initialized = True

        if "robot_js" in config:
            self._init_info["robot_js"] = config["robot_js"]
            self.robot.set_joint_positions(config["robot_js"])
            self.world.step(render=False)

        if "grasped" in config:
            self._init_info["grasped"] = config["grasped"]
            self._recover_grasped(
                name=config["grasped"]["name"],
                pos=config["grasped"]["grasped_pos"],
                ori=config["grasped"]["grasped_ori"],
            )
            self.world.step(render=False)

        # HACK step twice for initializing
        self.world.step()
        self.world.step()

    def get_init_info(self):
        """Return a copy of the initialization metadata collected so far."""
        return self._init_info.copy()

    def get_world_view_name(self) -> str:
        """Name of the default overview camera."""
        return self._default_camera

    def get_ego_view_name(self) -> str:
        """Name of the wrist camera used for egocentric viewpoints."""
        return "robot_wrist_camera"

    def _auto_step_simulation(self):
        """Perform automatic simulation steps to ensure physics stabilization.

        Steps the simulation multiple times to allow physics to settle
        and ensure stable object positions.
        """
        _AUTO_STEP_COUNT = 2
        for _ in range(_AUTO_STEP_COUNT):
            self.world.step()

    def _update_robot(self, pos, ori, synchronous=True):
        """Update robot position and orientation in the simulation.

        Moves the robot to the specified position and orientation, handling
        grasped object updates and optional motion planner reset.

        Args:
            pos: Target position as [x, y, z] array
            ori: Target orientation as [w, x, y, z] quaternion
            synchronous: Whether to reset the motion planner after update
        """
        new_ee_pos, new_ee_ori = self.robot.estimate_ee_pose(pos, ori)
        self._update_grasped(np.concatenate((new_ee_pos, new_ee_ori)))
        self.robot.set_world_pose(position=pos, orientation=ori)
        # Ensure the scene is updated
        self._auto_step_simulation()
        if synchronous and self.planner is not None:
            self.planner.reset_robot()

    _LIGHT_LIMIT_X = (-0.5, 0.5)
    _LIGHT_LIMIT_Y = (-0.5, 0.5)

    def randomize_initial_state_around(self, target: Literal["shelf", "table"]):
        """Randomize camera, robot, and grasped object states around a target zone."""
        self._random_initialized = True

        cam_name = self.get_world_view_name()

        if target == "table":
            rx, ry, rz = (0.9, 1.1), (-0.5, 0.5), (1.2, 1.7)  # allow top-down view
            tgt = self.table
        elif target == "shelf":
            rx, ry, rz = (1.4, 1.6), (-0.5, 0.5), (1.2, 1.5)
            tgt = self.shelf
        else:
            raise ValueError(target)

        axes_origin, axes_rotation = tgt.get_axes()
        focus_old = self.camera_manager._reference_focus_position[cam_name]

        if target == "table":
            bias_x = self.table.size_x / 2 + random.uniform(
                -0.1, 0.1
            )  # look at front edge
            bias_y = random.uniform(-tgt.size_y / 4, tgt.size_y / 4)  # look at middle
            bias_z = self.table.height + random.uniform(-0.1, 0.1)  # look at top
        else:
            bias_x = self.shelf.depth / 2 + random.uniform(
                -0.1, 0.1
            )  # look at front edge
            bias_y = random.uniform(-tgt.width / 4, tgt.width / 4)  # look at middle
            bias_z = self.shelf.height / 2  # look at exactmiddle

        offset_local = np.array(
            [
                random.uniform(*rx),
                random.uniform(*ry),
                random.uniform(*rz),
            ],
            dtype=float,
        )

        dx, dy = -tgt.facing[0], -tgt.facing[1]
        yaw = np.arctan2(dy, dx)
        focus_new = np.array(
            [
                axes_origin[0] + bias_x * np.cos(yaw) - bias_y * np.sin(yaw),
                axes_origin[1] + bias_x * np.sin(yaw) + bias_y * np.cos(yaw),
                axes_origin[2] + bias_z,
            ],
            dtype=float,
        )

        cam_target_pos_w, _ = from_axes_to_world(
            offset_local,
            axes_origin=axes_origin,
            axes_rotation=axes_rotation,
        )

        wv_cam = self.camera_manager.get_camera(self.get_world_view_name())
        cam_cur_pos_w, _ = wv_cam.get_world_pose()
        cam_cur_pos_w = np.asarray(cam_cur_pos_w, dtype=float)
        cam_target_pos_w = np.asarray(cam_target_pos_w, dtype=float)

        cam_translation = cam_target_pos_w - cam_cur_pos_w
        focus_translation = focus_new - focus_old

        self._init_info["post_view_translation"] = {
            "view": (
                cam_target_pos_w
                - self._world_view_base_pos
            ).tolist(),
            "focus": (
                focus_new
                - self._world_view_base_focus
            ).tolist(),
        }

        self.camera_manager.update_camera_pose(
            self._default_camera, cam_translation, focus_translation
        )

        self.world.step()

        # 2) Randomize robot
        if self.robot is None:
            self._auto_step_simulation()
            return
        self.drive_by_camera(self._default_camera, randomize=True, target=target)
        robot_js = self.robot.get_joint_positions()
        self._init_info["robot_js"] = robot_js.tolist()

        if self._grasped is not None:
            ee_pos, ee_ori = self.robot.end_effector.get_world_pose()
            R_we = R.from_quat(ee_ori, scalar_first=True)
            grasped_pos = ee_pos + R_we.apply(self._grasped[3])  # W←O position
            grasped_ori = (R_we * self._grasped[4]).as_quat(
                scalar_first=True
            )  # W←O rotation
            self._init_info["grasped"] = {
                "name": self._grasped[0].name,
                "grasped_pos": grasped_pos.tolist(),
                "grasped_ori": grasped_ori.tolist(),
            }

        self._auto_step_simulation()

    def _recover_grasped(self, name: str, pos: Sequence[float], ori: Sequence[float]):
        obj = self._objects.get(name)
        if obj is None:
            self.LOGGER.error("Object %s not found during recover grasped", name)
            return

        pos_tol_m = self._RECOVER_GRASP_REL_POS_TOL_M
        ori_tol_deg = self._RECOVER_GRASP_REL_ORI_TOL_DEG
        max_attempts = self._RECOVER_GRASP_MAX_ATTEMPTS

        target_pos = np.asarray(pos, dtype=float)
        target_ori = np.asarray(ori, dtype=float)

        def _quat_error_deg(q_ref: np.ndarray, q_new: np.ndarray) -> float:
            r_ref = R.from_quat(q_ref, scalar_first=True)
            r_new = R.from_quat(q_new, scalar_first=True)
            rel = r_ref.inv() * r_new
            return float(np.degrees(np.linalg.norm(rel.as_rotvec())))

        def _relative_pose_to_grasp_point(
            obj_pos: np.ndarray,
            obj_ori: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            gp_pos, gp_ori = self.robot.get_grasp_point_pose()
            r_gp = R.from_quat(gp_ori, scalar_first=True)
            r_obj = R.from_quat(obj_ori, scalar_first=True)
            rel_pos = r_gp.inv().apply(np.asarray(obj_pos) - np.asarray(gp_pos))
            rel_ori = (r_gp.inv() * r_obj).as_quat(scalar_first=True)
            return rel_pos, rel_ori

        rel_pos_err = float("inf")
        rel_ori_err = float("inf")

        for attempt in range(1, max_attempts + 1):
            if self.get_grasped_object() is not None:
                self.detach()

            obj.prim.set_world_pose(target_pos, target_ori)
            rigid = obj.get_rigid_prim()
            if rigid is not None:
                rigid.set_linear_velocity(np.zeros(3, dtype=float))
                rigid.set_angular_velocity(np.zeros(3, dtype=float))

            expect_rel_pos, expect_rel_ori = _relative_pose_to_grasp_point(
                target_pos,
                target_ori,
            )

            mass_api = UsdPhysics.MassAPI.Apply(obj.prim.prim)
            density = mass_api.GetDensityAttr().Get()
            rb_api = PhysxSchema.PhysxRigidBodyAPI(obj.prim.prim)
            rb_api.CreateDisableGravityAttr(True)

            self.world.step(render=False)

            self._grasp_joint_path = (
                physx_utils.createJoint(
                    self.world.stage,
                    "Fixed",
                    self.robot.end_effector.prim,
                    obj.prim.prim,
                )
                .GetPath()
                .pathString
            )
            mass_api.GetDensityAttr().Set(density / 100)

            ee_pos, ee_ori = self.robot.end_effector.get_world_pose()
            bound_pos, bound_ori = obj.get_world_pose()
            rot_we = R.from_quat(ee_ori, scalar_first=True)
            rot_wo = R.from_quat(bound_ori, scalar_first=True)
            rel_rot = rot_we.inv() * rot_wo
            rel_pos = rot_we.inv().apply(np.asarray(bound_pos) - np.asarray(ee_pos))

            self._grasped = (obj, density, self._grasp_joint_path, rel_pos, rel_rot)
            self.planner.do_attach(ee_pos, ee_ori, f"obstacle_{obj.name}")

            self.world.step(render=False)

            cur_pos, cur_ori = obj.get_world_pose()
            got_rel_pos, got_rel_ori = _relative_pose_to_grasp_point(
                np.asarray(cur_pos),
                np.asarray(cur_ori),
            )
            rel_pos_err = float(np.linalg.norm(got_rel_pos - expect_rel_pos))
            rel_ori_err = _quat_error_deg(expect_rel_ori, got_rel_ori)
            if rel_pos_err <= pos_tol_m and rel_ori_err <= ori_tol_deg:
                return

            self.LOGGER.warning(
                "Recover grasped pose check failed at attempt %d/%d for %s: "
                "rel_pos_err=%.4fm, rel_ori_err=%.2fdeg",
                attempt,
                max_attempts,
                obj.name,
                rel_pos_err,
                rel_ori_err,
            )

            if self.get_grasped_object() is not None:
                self.detach()
            self.world.step(render=False)

        raise RuntimeError(
            "Recover grasped pose check failed for "
            f"{obj.name} after {max_attempts} attempts: "
            f"rel_pos_err={rel_pos_err:.4f}m, rel_ori_err={rel_ori_err:.2f}deg "
            f"(tol_pos={pos_tol_m:.4f}m, tol_ori={ori_tol_deg:.2f}deg)"
        )

    def _set_world_view(
        self, view_translation: np.ndarray, focus_translation: np.ndarray
    ):
        self.camera_manager.update_camera_pose(
            self._default_camera,
            view_translation,
            focus_translation,
        )
        self.world.step()

    def add_or_set_object(
        self,
        obj: Any,
        position: np.ndarray | None = None,
        orientation: np.ndarray | None = None,
        obstacle: bool = True,
    ) -> None:
        """Add or update an object in the environment.

        Extends the base method to track books specifically in the books dictionary.

        Args:
            obj: Object to add or update
            position: Position to set the object to (np.ndarray | None)
            orientation: Orientation to set the object to (np.ndarray | None)
            obstacle: Whether to add the object to obstacles list
        """
        super().add_or_set_object(obj, position, orientation, obstacle)
        if isinstance(obj, Book):
            self.books[obj.name] = obj

    def _get_obstacle_dict(self):
        """Get obstacle dictionary including bookshelf obstacles.

        Extends the base obstacle dictionary to include bookshelf panels
        and structural elements as obstacles for motion planning.

        Returns:
            Dictionary containing all obstacles in the environment,
            including bookshelf components
        """
        d = super()._get_obstacle_dict()

        # merge shelf obstacles under cuboid
        if self.shelf is not None:
            shelf_obs = self.shelf.get_obstacles()
            if shelf_obs:
                d.setdefault("cuboid", {}).update(shelf_obs)

        # merge fixed obstacles
        for k, rec in self._fixed_obstacles.items():
            d.setdefault(k, {}).update(rec)

        return d

    def _set_table(self, config_dict):
        """Create and configure the table for bookshelf placement.

        Loads table assets, scales to appropriate size based on configuration,
        positions the table relative to the robot, and initializes it in
        the simulation.

        Args:
            config_dict: Table configuration containing:
                - distance: Distance from robot to table
                - offset: Lateral offset from robot center
                - large: Flag for large table size (bool | None)
        """
        idx = config_dict.get("idx", None)
        if idx is None:
            tables = AssetLoader.list_tables()
            idx = random.randint(0, len(tables) - 1)
        self._init_info["table_idx"] = idx

        usd_path, default_cfg = Table.load_config_from_directory(
            AssetLoader.get_table(idx)
        )
        self.table = Table("table", "/World/Objects/table", usd_path, default_cfg)
        self.world.step()
        self.table.set_pose(config_dict["distance"], config_dict["offset"], [-1, 0, 0])
        self.table.initialize()
        self._obstacles.append(self.table)
        self.world.step()

    # ==== Room & Wall Constants (easy to tweak) ====
    _ROOM_SPAN_X = 4.0  # N-S
    _ROOM_SPAN_Y = 5.0  # E-W
    _WALL_THICKNESS = 0.20  # 200mm
    _WALL_HEIGHT = 3.0  #

    # Window parameters (north wall, x > 0)
    _WINDOW_WIDTH = 1.2  #
    _WINDOW_SILL_TOP = 0.6  #
    _WINDOW_BODER = 0.3
    _WINDOW_HEIGHT = 2  # top =2.40 m
    # Ceiling thickness (use wall thickness for uniformity)
    _CEILING_THICKNESS = _WALL_THICKNESS
    # Floor
    _FLOOR_PLANE_PATH = "/World/groundPlane"

    def _set_floor(self, config_dict):
        # ----- floor texture -----
        floor_tid = config_dict.get("floor_texture") or random.choice(
            list(AssetLoader.list_textures("floor").keys())
        )
        self.ground_plane.xform_prim.apply_visual_material(
            AssetLoader.get_texture_material("floor", floor_tid)
        )
        scale = (
            (self._ROOM_SPAN_X + 2 * self._WALL_THICKNESS) / 100,
            (self._ROOM_SPAN_Y + 2 * self._WALL_THICKNESS) / 100,
            1.0,
        )
        self.ground_plane.xform_prim.set_local_scale(scale)
        self._init_info["floor_texture"] = floor_tid

    def _set_room(self, config_dict):
        """Build a rectangular room with walls, ceiling, and window opening."""
        window_left = config_dict["bookshelf"]["default_settings"]["facing"] == "left"

        self._set_background(config_dict, window_left)
        self._set_floor(config_dict)

        # ---------- Materials ----------
        wall_tid = config_dict.get("wall_texture") or random.choice(
            list(AssetLoader.list_textures("wall").keys())
        )
        ceiling_tid = config_dict.get("ceiling_texture") or random.choice(
            list(AssetLoader.list_textures("ceiling").keys())
        )
        wall_mat = AssetLoader.get_texture_material("wall", wall_tid)
        ceiling_mat = AssetLoader.get_texture_material("ceiling", ceiling_tid)
        self._init_info.update(
            {"wall_texture": wall_tid, "ceiling_texture": ceiling_tid}
        )

        # ---------- Geometry base values ----------
        dx, dy = self._ROOM_SPAN_X / 2.0, self._ROOM_SPAN_Y / 2.0
        hx, hy = (
            self._ROOM_SPAN_X + 2 * self._WALL_THICKNESS,
            self._ROOM_SPAN_Y + 2 * self._WALL_THICKNESS,
        )
        hz = self._WALL_HEIGHT / 2.0
        base = 1.0

        # -----

        def _cube(name, pos, size_xyz: tuple, v_mat):
            scale = tuple(s / base for s in size_xyz)
            obs_id = f"obstacle_fixed_{name}"
            self._fixed_obstacles["cuboid"][obs_id] = {
                "dims": list(size_xyz),
                "pose": [*pos, 1, 0, 0, 0],
            }

            return FixedCuboid(
                name=name,
                prim_path=f"/World/Room/{name}",
                size=base,
                visual_material=v_mat,
                position=np.array(pos),
                orientation=np.array((1, 0, 0, 0)),
                scale=np.array(scale),
            )

        # ---------- Walls ----------
        if window_left:
            name, pos_y = ("east", -dy)
            self._add_glass_wall(-pos_y)
        else:
            name, pos_y = ("west", dy)
            self._add_glass_wall(-pos_y)
        _cube(
            name,
            (0.0, pos_y + np.sign(pos_y) * self._WALL_THICKNESS / 2, hz),
            (hx, self._WALL_THICKNESS, self._WALL_HEIGHT),
            wall_mat,
        )

        _cube(
            "south",
            (-dx - self._WALL_THICKNESS / 2, 0.0, hz),
            (self._WALL_THICKNESS, hy, self._WALL_HEIGHT),
            wall_mat,
        )

        # ---------- North wall with window ----------
        window_top = self._WINDOW_SILL_TOP + self._WINDOW_HEIGHT
        header_h = self._WALL_HEIGHT - window_top
        side_len = (hy - self._WINDOW_WIDTH) / 2.0
        assert side_len > 0.0, "Window too wide for available wall span."

        if window_left:
            left_w = self._WINDOW_BODER + self._WALL_THICKNESS
            left_cy = dy - left_w / 2.0
            win_cy = left_cy - left_w / 2.0 - self._WINDOW_WIDTH / 2.0
            right_w = hy - left_w - self._WINDOW_WIDTH - self._WALL_THICKNESS
            right_cy = win_cy - self._WINDOW_WIDTH / 2.0 - right_w / 2.0
        else:
            right_w = self._WINDOW_BODER + self._WALL_THICKNESS
            right_cy = -dy + right_w / 2.0
            win_cy = right_cy + right_w / 2.0 + self._WINDOW_WIDTH / 2.0
            left_w = hy - right_w - self._WINDOW_WIDTH - self._WALL_THICKNESS
            left_cy = win_cy + self._WINDOW_WIDTH / 2.0 + left_w / 2.0

        wx = dx + self._WALL_THICKNESS / 2
        _cube(
            "north_left_jamb",
            (wx, left_cy, hz),
            (self._WALL_THICKNESS, left_w, self._WALL_HEIGHT),
            wall_mat,
        )
        _cube(
            "north_right_jamb",
            (wx, right_cy, hz),
            (self._WALL_THICKNESS, right_w, self._WALL_HEIGHT),
            wall_mat,
        )
        _cube(
            "north_window_sill",
            (wx, win_cy, self._WINDOW_SILL_TOP / 2.0),
            (self._WALL_THICKNESS, self._WINDOW_WIDTH, self._WINDOW_SILL_TOP),
            wall_mat,
        )
        _cube(
            "north_window_header",
            (wx, win_cy, window_top + header_h / 2.0),
            (self._WALL_THICKNESS, self._WINDOW_WIDTH, header_h),
            wall_mat,
        )

        # ---------- Ceiling ----------
        _cube(
            "ceiling",
            (0.0, 0.0, self._WALL_HEIGHT + self._CEILING_THICKNESS / 2.0),
            (hx, hy, self._CEILING_THICKNESS),
            ceiling_mat,
        )

        # ---------- Window reveal liners ----------
        reveal_t = min(0.002, self._WALL_THICKNESS * 0.4)
        inset, x_depth = 1e-4, max(self._WALL_THICKNESS - 2e-4, 1e-3)
        zc = self._WINDOW_SILL_TOP + self._WINDOW_HEIGHT / 2.0
        wy = self._WINDOW_WIDTH

        for name, off_y in (
            ("north_window_reveal_left", wy / 2.0 - reveal_t / 2.0 - inset),
            ("north_window_reveal_right", -wy / 2.0 + reveal_t / 2.0 + inset),
        ):
            _cube(
                name,
                (wx, win_cy + off_y, zc),
                (x_depth, reveal_t, self._WINDOW_HEIGHT),
                ceiling_mat,
            )

        for name, zc2 in (
            (
                "north_window_reveal_sill",
                self._WINDOW_SILL_TOP + reveal_t / 2.0 + inset,
            ),
            ("north_window_reveal_header", window_top - reveal_t / 2.0 - inset),
        ):
            _cube(name, (wx, win_cy, zc2), (x_depth, wy, reveal_t), ceiling_mat)

        self._add_ceiling_light(window_left)
        self._add_window(win_cy)
        self._add_room_door(window_left)

    def _add_glass_wall(self, pos_y: bool):
        # Load asset
        dir_path = get_assets_path() / "subassembly" / "glass_wall"
        usd_path, config = UsdObject.load_config_from_directory(dir_path)
        g_wall = UsdObject(
            name="glass_wall",
            prim_path="/World/Room/glass_wall",
            usd_path=usd_path,
            config=config,
        )

        # Extract original size (robust to asset key names)
        s = config["SubAssembly"]["Size"]
        old_x, old_y, old_z = s["SizeX"], s["SizeY"], s["SizeZ"]

        world_x = 0
        world_y = pos_y + np.sign(pos_y) * (self._WALL_THICKNESS / 2)

        # Place at the opening center: z at sill + height/2, y centered
        if pos_y < 0:
            yaw = -90
        else:
            yaw = 90
        ori = R.from_euler("XYZ", [0, 0, yaw], degrees=True).as_quat(scalar_first=True)
        g_wall.prim.set_world_pose((world_x, world_y, 0), ori)

        thickness = float(self._WALL_THICKNESS)
        width = float(self._ROOM_SPAN_X)
        height = float(self._WALL_HEIGHT)

        ratio = [thickness / old_x, width / old_y, height / old_z]
        g_wall._delta_scale(ratio)
        obs_id = "obstacle_fixed_glass_wall"
        self._fixed_obstacles["cuboid"].update(
            {
                obs_id: {
                    "dims": [width, thickness, height],
                    "pose": [world_x, world_y, height / 2, 1, 0, 0, 0],
                }
            }
        )

    def _add_window(self, center_y: float):
        """Add the window asset on the north wall.

        The window USD's reference is at its geometric center.
        We scale it to match the opening: X=wall thickness (slightly reduced),
        Y=_WINDOW_WIDTH, Z=_WINDOW_HEIGHT, and place it so the window sill top
        is at _WINDOW_SILL_TOP and centered on Y.
        """
        # Load asset
        dir_path = get_assets_path() / "subassembly" / "window"
        usd_path, config = UsdObject.load_config_from_directory(dir_path)
        win = UsdObject(
            name="window",
            prim_path="/World/Room/window",
            usd_path=usd_path,
            config=config,
        )

        # Extract original size (robust to asset key names)
        s = config["SubAssembly"]["Size"]
        old_y, old_z = s["SizeY"], s["SizeZ"]

        # Place at the opening center: z at sill + height/2, y centered
        distance_x = self._ROOM_SPAN_X / 2.0 + self._WALL_THICKNESS / 2.0
        ori = (0.0, 0.0, 0.0, 1.0)  # facing -x, yaw 180
        win.prim.set_world_pose((distance_x, center_y, self._WINDOW_SILL_TOP), ori)

        new_y = float(self._WINDOW_WIDTH)
        new_z = float(self._WINDOW_HEIGHT)

        ratio = [1.0, new_y / old_y, new_z / old_z]
        win._delta_scale(ratio)

        self.add_or_set_object(win)

    def _add_room_door(self, on_left: bool):
        dir_path = get_assets_path() / "subassembly" / "room_door"
        usd_path, config = UsdObject.load_config_from_directory(dir_path)
        door_width = config["SubAssembly"]["Size"]["SizeY"]
        door = UsdObject(
            name="room_door",
            prim_path="/World/Room/room_door",
            usd_path=usd_path,
            config=config,
        )

        if on_left:
            center_y = self._ROOM_SPAN_Y / 2 - self._WINDOW_BODER - door_width / 2
            yaw = 0
        else:
            center_y = -self._ROOM_SPAN_Y / 2 + self._WINDOW_BODER + door_width / 2
            yaw = 180
        distance_x = -self._ROOM_SPAN_X * 0.5
        pos = [distance_x, center_y, 0.0]
        ori = R.from_euler("XYZ", [0, 0, yaw], degrees=True).as_quat(scalar_first=True)
        door.prim.set_world_pose(pos, ori)
        door.initialize()

    def _add_ceiling_light(self, window_left: bool):
        # Load asset
        dir_path = get_assets_path() / "subassembly" / "ceiling_light"
        usd_path, config = UsdObject.load_config_from_directory(dir_path)
        light = UsdObject(
            name="ceiling_light",
            prim_path="/World/Room/ceiling_light",
            usd_path=usd_path,
            config=config,
        )

        # Ceiling underside is at
        x = 0
        y = 0
        z = self._WALL_HEIGHT
        light.prim.set_world_pose(position=(x, y, z))

        light.initialize()

    _PITCH_BACKGROUND = 4

    def _set_background(
        self,
        config_dict,
        window_left,
    ):
        self.light.CreateIntensityAttr().Set(500.0)

        texture_val = config_dict.get("background_texture")
        if texture_val is None:
            candidates = AssetLoader.list_textures("background").values()
            selected = random.choice(list(candidates))
            texture_val = Path(selected).relative_to(get_root_path()).as_posix()
        self._init_info["background_texture"] = texture_val

        yaw_deg = config_dict.get("background_yaw")
        if yaw_deg is None:
            yaw_deg = random.uniform(0, 360)
        self._init_info["background_yaw"] = float(yaw_deg)

        self.light.CreateTextureFileAttr().Set(Sdf.AssetPath(texture_val))

        rx = 0.0
        ry = self._PITCH_BACKGROUND
        rz = yaw_deg
        UsdGeom.XformCommonAPI(self.light).SetRotate((rx, ry, rz))

        stage = self.world.stage
        light_2: DistantLight = DistantLight.Define(stage, "/World/base_light_2")
        light_2.CreateIntensityAttr(defaultValue=200)
        if window_left:
            rx = random.uniform(-60.0, -45.0)
        else:
            rx = random.uniform(45.0, 60.0)
        ry = 0
        rz = random.uniform(-45.0, 45.0)
        UsdGeom.XformCommonAPI(light_2).SetRotate((rx, ry, rz))

    def _set_bookshelf(self, cfg: dict) -> Shelf:
        """Create and configure the bookshelf from configuration.

        Calculates bookshelf dimensions, determines placement position and
        orientation based on configuration settings, and builds the bookshelf
        using the BookshelfBuilder.

        Args:
            cfg: Bookshelf configuration containing:
                - column_widths: list of column widths
                - col: Number of columns
                - depth: Bookshelf depth
                - back_panel: Whether to include back panel
                - default_settings: Placement settings (dict | None):
                    - facing: Direction bookshelf faces ("back", "left", "right")
                    - placement: Position relative to table ("left", "right", "middle")
                    - tabletop: Whether to place on table surface

        Returns:
            Configured Bookshelf object
        """
        total_width = sum(cfg["column_widths"]) + (cfg["col"] + 1) * PANEL_THICKNESS
        total_depth = cfg["depth"] + (PANEL_THICKNESS * 2 if cfg["back_panel"] else 0)

        # Resolve shelf texture (explicit config or random pick) and record it.
        texture_key = cfg.get("texture")
        if texture_key is None:
            tex_map = AssetLoader.list_textures("shelf")
            if tex_map:
                texture_key = random.choice(list(tex_map.keys()))
                cfg["texture"] = texture_key
        if texture_key is not None:
            self._init_info["shelf_texture"] = texture_key

        if "default_settings" in cfg:
            facing = cfg["default_settings"]["facing"]
            placement = cfg["default_settings"]["placement"]
            tabletop = cfg["default_settings"]["tabletop"]

            # a) facing direction -> rotation & footprint
            match facing:
                case "back":
                    shelf_x, shelf_y = total_depth, total_width
                    rotation = 180
                case "left":
                    shelf_x, shelf_y = total_width, total_depth
                    rotation = 90
                case "right":
                    shelf_x, shelf_y = total_width, total_depth
                    rotation = -90
                case _:
                    raise ValueError("unknown facing")

            # b) position (depends on self.table)
            if tabletop or placement != "middle":
                assert self.table is not None
            if tabletop:
                pos_x, pos_y = self.table.get_labeled_layout_placement(
                    placement, shelf_x, shelf_y
                )
                pos_z = self.table.height
            else:
                match placement:
                    case "left":
                        pos_x = 0
                        pos_y = self._ROOM_SPAN_Y / 2 - total_depth / 2
                    case "right":
                        pos_x = 0
                        pos_y = -self._ROOM_SPAN_Y / 2 + total_depth / 2
                    case _:
                        raise ValueError()
                pos_z = 0

            cfg["rotation"] = rotation
            cfg["position"] = [pos_x, pos_y, pos_z]

        return ShelfBuilder.from_config(
            cfg,
            position=cfg.get("position"),
            rotation=cfg.get("rotation", 0),
        )

    def _resolve_pose_from_cfg(
        self, item_cfg: dict, reference: str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Resolve world pose from an item config that may specify absolute or relative values.

        - 'position' (world) and 'orientation' (world quaternion)
        - OR 'translation' (local to refer_obj) and 'orientation' (local quaternion)
        'reference' in ['table', 'shelf']
        Returns (position, orientation) both as numpy arrays (pos (3,), quat (4,) scalar-first).
        Raises ValueError for invalid cfg.
        """
        if reference == "table":
            refer_obj = self.table
        elif reference == "shelf":
            refer_obj = self.shelf
        else:
            refer_obj = None

        if "position" in item_cfg:
            position = np.asarray(item_cfg["position"], dtype=float)
            orientation = np.asarray(item_cfg["orientation"], dtype=float)
            return position, orientation
        elif "translation" in item_cfg:
            if refer_obj is None:
                raise ValueError("translation specified but no refer_obj provided")
            axes_origin, axes_rotation = refer_obj.get_axes()
            local_trans = np.asarray(item_cfg["translation"], dtype=float)
            local_ori = np.asarray(item_cfg["orientation"], dtype=float)
            # from_axes_to_world expects (local_trans, local_ori, axes_origin, axes_rotation)
            position, orientation = from_axes_to_world(
                local_trans,
                local_ori,
                axes_origin=axes_origin,
                axes_rotation=axes_rotation,
            )
            return np.asarray(position, dtype=float), np.asarray(
                orientation, dtype=float
            )
        else:
            raise ValueError("cfg must contain either 'position' or 'translation'")

    def _set_bookends(self, config: dict[str, dict[str, Any]]):
        """Create and configure bookend objects for books.

        Bookends are physical objects that help position books in the environment.
        Each bookend is created as a Bookend object with specified properties.

        Args:
            config: Book configuration dictionary containing bookend information
        """
        for book_cfg in config.values():
            if "supporters" in book_cfg:
                for sup_cfg in book_cfg["supporters"]:
                    # TODO: unify all bookend assets to base_center anchor.
                    pose_anchor = "base_center"
                    directory = sup_cfg["directory"]
                    if isinstance(directory, str) and not directory.startswith(
                        "bookends/flat"
                    ):
                        pose_anchor = "support_face"
                    usd_path, asset_cfg = Bookend.load_config_from_directory(directory)
                    sup = Bookend(
                        name=sup_cfg["name"],
                        prim_path=f"/World/Objects/{sup_cfg['name']}",
                        usd_path=usd_path,
                        size=sup_cfg["size"],
                        config=asset_cfg,
                        pose_anchor=pose_anchor,
                    )
                    scale_to = sup_cfg["size"]
                    sup.scale_to(scale_to[0], scale_to[1], scale_to[2])
                    position, orientation = self._resolve_pose_from_cfg(
                        sup_cfg,
                        reference=book_cfg.get("reference", None),
                    )
                    self.add_or_set_object(sup, position, orientation)

    def set_book_from_config(self, config: dict[str, dict[str, Any]]) -> None:
        """Create and place books from configuration dictionary.

        Loads book configurations and creates Book objects with specified
        sizes and positions. Books are added to both the environment and
        the books dictionary.

        Args:
            config: Dictionary mapping book names to their configurations:
                - directory: Directory containing book assets
                - position: Book position [x, y, z]
                - orientation: Book orientation [w, x, y, z]
                - size: Book dimensions (height, width, thickness) as dict | None
        """
        self._set_bookends(config)

        for book_name, book_cfg in config.items():
            directory = book_cfg["directory"]
            usd_path, asset_cfg = Book.load_config_from_directory(directory)
            book = Book(book_name, f"/World/Objects/{book_name}", usd_path, asset_cfg)
            if "size" in book_cfg:
                book.scale_to(
                    book_cfg["size"]["height"],
                    book_cfg["size"]["width"],
                    book_cfg["size"]["thickness"],
                )
            position, orientation = self._resolve_pose_from_cfg(
                book_cfg,
                reference=book_cfg.get("reference", None),
            )
            self.add_or_set_object(book, position, orientation)

    def set_deco_from_config(self, config: dict[str, dict[str, Any]]) -> None:
        """Create and place books from configuration dictionary.

        Loads book configurations and creates Book objects with specified
        sizes and positions. Books are added to both the environment and
        the books dictionary.

        Args:
            config: Dictionary mapping book names to their configurations:
                - directory: Directory containing book assets
                - position: Book position [x, y, z]
                - orientation: Book orientation [w, x, y, z]
                - size: Book dimensions (height, width, thickness) as dict | None
        """
        for deco_id, deco_cfg in config.items():
            directory = deco_cfg["directory"]
            usd_path, asset_cfg = FixedDecoration.load_config_from_directory(directory)
            if deco_id in ("table_back_deco", "shelf_aside_deco") or deco_cfg.get(
                "fixed", False
            ):
                deco = FixedDecoration(
                    deco_id,
                    f"/World/Objects/{deco_id}",
                    usd_path,
                    asset_cfg,
                )
            else:
                deco = RigidDecoration(
                    deco_id,
                    f"/World/Objects/{deco_id}",
                    usd_path,
                    asset_cfg,
                )
            position, orientation = self._resolve_pose_from_cfg(
                deco_cfg,
                reference=deco_cfg.get("reference", None),
            )
            self.add_or_set_object(deco, position, orientation)

    _EE_SPAN_X = (0.5, 0.1)
    _EE_SPAN_Y = (0, 0.2)
    _EE_SPAN_Z = (-0.4, 0.1)  # 0.5 at max
    _EE_SPAN_PI = (-22.5, 22.5)  # 45 at max
    _EE_SPAN_YA = (0, 22.5)  # 45 at max
    _EE_SPAN_RO = (0, 45)
    _EE_SPAN_RO_SHELF_CENTER = (-90.0, 90.0)
    _EE_SPAN_RO_SHELF_JITTER = 30.0

    def drive_by_camera(
        self,
        camera_name: str,
        randomize: bool = False,
        translation=None,
        target: Literal["table", "shelf"] = "table",
    ):
        """Move the robot to a grasp point expressed in a camera's frame."""
        axes_origin, axes_rotation = self.camera_manager.get_camera_axes(camera_name)
        if translation is None:
            translation = [
                self._EE_SPAN_X[0],
                self._EE_SPAN_Y[0],
                self._EE_SPAN_Z[0],
            ]
        if randomize:
            translation = [
                translation[0]
                + random.uniform(-self._EE_SPAN_X[1], self._EE_SPAN_X[1]),
                translation[1]
                + random.uniform(-self._EE_SPAN_Y[1], self._EE_SPAN_Y[1]),
                translation[2]
                + random.uniform(-self._EE_SPAN_Z[1], self._EE_SPAN_Z[1]),
            ]

        new_gp_pos, _ = from_axes_to_world(
            np.array(translation), axes_origin=axes_origin, axes_rotation=axes_rotation
        )

        if randomize:
            pi = self._EE_SPAN_PI[0] + random.uniform(
                -self._EE_SPAN_PI[1], self._EE_SPAN_PI[1]
            )
            ya = self._EE_SPAN_YA[0] + random.uniform(
                -self._EE_SPAN_YA[1], self._EE_SPAN_YA[1]
            )
            if target == "shelf":
                ro_center = random.choice(self._EE_SPAN_RO_SHELF_CENTER)
                ro = ro_center + random.uniform(
                    -self._EE_SPAN_RO_SHELF_JITTER, self._EE_SPAN_RO_SHELF_JITTER
                )
            else:
                ro = self._EE_SPAN_RO[0] + random.uniform(
                    -self._EE_SPAN_RO[1], self._EE_SPAN_RO[1]
                )
        else:
            pi = self._EE_SPAN_PI[0]
            ya = self._EE_SPAN_YA[0]
            ro = self._EE_SPAN_RO[0]

        delta_rot = R.from_euler("XYZ", [ro, pi, ya], degrees=True)
        new_gp_ori = (axes_rotation * delta_rot).as_quat(scalar_first=True)

        result = self.plan_with_grasp_point([new_gp_pos], [new_gp_ori])
        success, actions = result[0], result[-1]
        if success:
            for act in actions:
                self.step(act)
            return True
        return False
