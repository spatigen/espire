"""Decoration placement helpers for synthesized study-room scenes."""

import math
import random
import warnings
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.app.synthesis.utils import are_quaternions_close
from espire.simulation.env.core.object import SingleRigidObject
from espire.simulation.env.object.decoration import FixedDecoration, RigidDecoration
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.asset import AssetLoader
from espire.simulation.utils.geometry.spatial_transform import (
    axes_to_rotation,
    to_axes,
)
from espire.utils.logger import get_logger


class SmallDecorationPlacer:
    """Place small decorations on the table or shelf."""

    LOGGER = get_logger(__qualname__)
    _FIT_R = 0.02

    _DECO_PATH = {
        "on_table": "/World/Objects/on_table_deco",
        "on_shelf": "/World/Objects/on_shelf_deco",
    }

    @classmethod
    def _load_decoration(
        cls, key: str, name: str, dir_path: str, is_rigid: bool
    ) -> RigidDecoration | FixedDecoration:
        """
        Load a decoration (rigid or fixed) from its directory.

        Supports keys with numeric suffixes, e.g. 'on_table_1', 'on_shelf_2'.
        The base prefix (e.g. 'on_table') determines the prim root path,
        while the suffix is appended to make the prim path unique.
        """
        # Determine base key by progressively stripping suffixes
        base_key = key
        if key not in cls._DECO_PATH:
            # Try to match patterns like 'on_table_1', 'on_shelf_3'
            for k in cls._DECO_PATH:
                if key.startswith(k + "_"):
                    base_key = k
                    break

        base_path = cls._DECO_PATH.get(base_key)
        if base_path is None:
            raise KeyError(f"Unsupported decoration key: {key}")

        # Construct a unique prim path if the key has a numeric suffix
        if key != base_key:
            prim_path = f"{base_path}_{key[len(base_key) + 1 :]}"
        else:
            prim_path = base_path

        # Load USD and config data
        usd_path, config = RigidDecoration.load_config_from_directory(dir_path)

        # Instantiate the correct type
        deco_cls = RigidDecoration if is_rigid else FixedDecoration
        deco = deco_cls(
            name=name, prim_path=prim_path, usd_path=usd_path, config=config
        )

        cls.LOGGER.debug(
            "[SmallDecorationPlacer.load_decoration] key=%s base=%s prim=%s rigid=%s",
            key,
            base_key,
            prim_path,
            is_rigid,
        )
        return deco

    @staticmethod
    def _verify_rigid_placement(
        init_pos,
        init_ori,
        final_pos,
        final_ori,
        bottom_height,
        *,
        height_tol=0.1,
        pos_tol=0.02,
        ori_tol=0.05,
    ) -> bool:
        """Verify that the settled rigid pose stayed within tolerance."""
        if final_pos[2] <= bottom_height - height_tol:
            SmallDecorationPlacer.LOGGER.debug(
                "[verify] penetration: final_z=%.4f <= bottom_height(%.4f)-tol(%.4f)",
                final_pos[2],
                bottom_height,
                height_tol,
            )
            return False  # penetrated the surface

        pos_diff = np.linalg.norm(final_pos[:2] - init_pos[:2])
        if pos_diff > pos_tol:
            SmallDecorationPlacer.LOGGER.debug(
                "[verify] horizontal drift too large: drift=%.4f > tol=%.4f",
                pos_diff,
                pos_tol,
            )
            return False  # moved too much horizontally

        if not are_quaternions_close(final_ori, init_ori, tol=ori_tol):
            SmallDecorationPlacer.LOGGER.debug(
                "[verify] rotation changed more than tol=%.4f", ori_tol
            )
            return False  # rotated too much

        SmallDecorationPlacer.LOGGER.debug("[verify] OK")
        return True

    _RETRY_LIMIT = 50
    _DROP_OFFSET_Z = 0.01  # to avoid initial penetration
    _TABLE_BORDER_X = 0.1  # avoid placing too close to table edge
    _TABLE_BORDER_Y = 0.2  # avoid placing too close to table edge
    _SHELF_FRONT_GAP_MIN = 0.03  # keep front edge at least 3cm behind shelf front
    _SHELF_FRONT_GAP_MAX = 0.08  # keep front edge within 8cm of shelf front

    @classmethod
    def place_on_table(
        cls, env: StudyRoomEnv, direction_tag: str | None = None
    ) -> tuple[RigidDecoration, dict[str, dict]]:
        """Place one rigid decoration on the table."""
        # Choose asset by tags
        tag_constraints = ["on_table", direction_tag] if direction_tag else ["on_table"]
        key = AssetLoader.choose_decoration(all_tags=tag_constraints)
        asset_name, dir_path = AssetLoader.get_decoration(key)
        cls.LOGGER.info(
            "[SmallDecorationPlacer.place_on_table] choose key=%s name=%s dir=%s tags=%s",
            key,
            asset_name,
            dir_path,
            tag_constraints,
        )

        # Load as rigid decoration
        deco_id = "on_table_deco_1"
        deco = cls._load_decoration(
            key="on_table_1", name=deco_id, dir_path=dir_path, is_rigid=True
        )
        assert isinstance(deco, RigidDecoration)

        # Compute effective XY radius to keep inside tabletop
        deco_radius = math.sqrt(deco.size_x**2 + deco.size_y**2) / 2
        cls.LOGGER.debug(
            "[place_on_table] deco size=(%.3f, %.3f, %.3f) radius_xy=%.3f",
            deco.size_x,
            deco.size_y,
            deco.size_z,
            deco_radius,
        )

        table = env.table
        center_pos = table.prim.get_world_pose()[0]
        center_pos[2] += table.height  # lift to tabletop height for initial drop

        # Compute sampling bounds on the tabletop (with borders and radius)
        x_min = center_pos[0] - table.size_x / 2 + deco_radius + cls._TABLE_BORDER_X
        x_max = center_pos[0] + table.size_x / 2 - deco_radius - cls._TABLE_BORDER_X
        y_min = center_pos[1] - table.size_y / 2 + deco_radius + cls._TABLE_BORDER_Y
        y_max = center_pos[1] + table.size_y / 2 - deco_radius - cls._TABLE_BORDER_Y

        cls.LOGGER.debug(
            "[place_on_table] table center=(%.3f, %.3f, %.3f) bounds x=[%.3f, %.3f] y=[%.3f, %.3f]",
            center_pos[0],
            center_pos[1],
            center_pos[2],
            x_min,
            x_max,
            y_min,
            y_max,
        )

        # Try placement with small random yaw and position sampling
        cnt = 0
        success = False
        final_deco_pos = None
        final_deco_ori = None

        while cnt < cls._RETRY_LIMIT:
            pos_x = random.uniform(x_min, x_max)
            pos_y = random.uniform(y_min, y_max)
            deco_pos = np.array([pos_x, pos_y, center_pos[2] + cls._DROP_OFFSET_Z])

            yaw = random.uniform(0, 2 * math.pi)
            deco_ori = R.from_euler("Z", yaw).as_quat(scalar_first=True)

            cls.LOGGER.debug(
                "[place_on_table] try=%d sample_pos=(%.3f, %.3f, %.3f) yaw=%.2fdeg",
                cnt + 1,
                deco_pos[0],
                deco_pos[1],
                deco_pos[2],
                math.degrees(yaw),
            )

            env.add_or_set_object(deco, position=deco_pos, orientation=deco_ori)
            final_deco_pos, final_deco_ori = deco.get_world_pose()

            cls.LOGGER.debug(
                "[place_on_table] try=%d settled_pos=(%.3f, %.3f, %.3f)",
                cnt + 1,
                final_deco_pos[0],
                final_deco_pos[1],
                final_deco_pos[2],
            )

            if cls._verify_rigid_placement(
                init_pos=deco_pos,
                init_ori=deco_ori,
                final_pos=final_deco_pos,
                final_ori=final_deco_ori,
                bottom_height=table.height,
            ):
                success = True
                cls.LOGGER.info(
                    "[place_on_table] SUCCESS at try=%d (name=%s)", cnt + 1, asset_name
                )
                break

            cnt += 1

        if not success:
            # Not fatal here; we continue to record the last pose for reproducibility.
            cls.LOGGER.info(
                "[place_on_table] FAILED after %d tries; using the last settled pose for export",
                cls._RETRY_LIMIT,
            )

        # Export pose in table-relative coordinates
        axes_origin, axes_rotation = table.get_axes()
        relative_pose = to_axes(
            final_deco_pos,
            final_deco_ori,
            axes_origin=axes_origin,
            axes_rotation=axes_rotation,
        )
        assert isinstance(relative_pose, tuple)

        cls.LOGGER.debug(
            "[place_on_table] export relative translation=(%.3f, %.3f, %.3f)",
            relative_pose[0][0],
            relative_pose[0][1],
            relative_pose[0][2],
        )

        return deco, {
            "on_table_deco_1": {
                "name": asset_name,
                "directory": dir_path,  # keep 'directory' as you used here
                "translation": relative_pose[0].tolist(),
                "orientation": relative_pose[1].tolist(),
                "reference": "table",
            }
        }

    @classmethod
    def place_2_on_table(
        cls, env: StudyRoomEnv, direction_tag: str | None = None
    ) -> tuple[list[RigidDecoration], dict[str, dict]] | None:
        """
        Place two small rigid decorations on the table, ensuring they are not overlapping.

        - The first decoration respects the given direction_tag (e.g., 'front_left')
        - The second ignores it and randomly picks another 'on_table' decoration
        - The two are placed at least (r1 + r2 + 0.05) apart in XY plane
        """

        def _choose_and_load_unique(
            tag_list: list[str], key_suffix: str, exclude_keys: set[str]
        ) -> tuple[RigidDecoration, str, str, str]:
            attempts = 0
            while True:
                key = AssetLoader.choose_decoration(all_tags=tag_list)
                if key not in exclude_keys or attempts > 10:
                    break
                attempts += 1
            asset_name, dir_path = AssetLoader.get_decoration(key)
            cls.LOGGER.info(
                "[SmallDecorationPlacer.place_2_on_table] choose key=%s name=%s dir=%s tags=%s",
                key,
                asset_name,
                dir_path,
                tag_list,
            )
            deco_id = f"on_table_deco_{key_suffix}"
            deco = cls._load_decoration(
                key=f"on_table_{key_suffix}",
                name=deco_id,
                dir_path=dir_path,
                is_rigid=True,
            )
            assert isinstance(deco, RigidDecoration)
            return deco, asset_name, dir_path, key

        # === Choose and load two distinct decorations ===
        used_keys = set()
        deco1, name1, dir1, key1 = _choose_and_load_unique(
            ["on_table", direction_tag] if direction_tag else ["on_table"],
            "1",
            used_keys,
        )
        used_keys.add(key1)

        deco2, name2, dir2, key2 = _choose_and_load_unique(["on_table"], "2", used_keys)

        table = env.table
        center_pos = table.prim.get_world_pose()[0]
        center_pos[2] += table.height

        # Compute bounds
        def _bounds_for(deco):
            deco_r = math.sqrt(deco.size_x**2 + deco.size_y**2) / 2
            x_min = center_pos[0] - table.size_x / 2 + deco_r + cls._TABLE_BORDER_X
            x_max = center_pos[0] + table.size_x / 2 - deco_r - cls._TABLE_BORDER_X
            y_min = center_pos[1] - table.size_y / 2 + deco_r + cls._TABLE_BORDER_Y
            y_max = center_pos[1] + table.size_y / 2 - deco_r - cls._TABLE_BORDER_Y
            return deco_r, (x_min, x_max, y_min, y_max)

        r1, bounds1 = _bounds_for(deco1)
        r2, bounds2 = _bounds_for(deco2)

        # === Placement loop for both ===
        def _try_place(deco, name, r, bounds, avoid_pos=None, avoid_r=None):
            cnt = 0
            while cnt < cls._RETRY_LIMIT:
                pos_x = random.uniform(bounds[0], bounds[1])
                pos_y = random.uniform(bounds[2], bounds[3])
                if avoid_pos is not None:
                    dist = math.hypot(pos_x - avoid_pos[0], pos_y - avoid_pos[1])
                    if dist < (r + avoid_r + 0.05):
                        cnt += 1
                        continue
                deco_pos = np.array([pos_x, pos_y, center_pos[2] + cls._DROP_OFFSET_Z])
                yaw = random.uniform(0, 2 * math.pi)
                deco_ori = R.from_euler("Z", yaw).as_quat(scalar_first=True)
                env.add_or_set_object(deco, position=deco_pos, orientation=deco_ori)
                final_pos, final_ori = deco.get_world_pose()
                if cls._verify_rigid_placement(
                    init_pos=deco_pos,
                    init_ori=deco_ori,
                    final_pos=final_pos,
                    final_ori=final_ori,
                    bottom_height=table.height,
                ):
                    cls.LOGGER.info(
                        "[place_2_on_table] SUCCESS (%s) at try=%d", name, cnt + 1
                    )
                    return final_pos, final_ori
                cnt += 1
            cls.LOGGER.warning(
                "[place_2_on_table] FAILED after %d tries for %s, using last pose",
                cls._RETRY_LIMIT,
                name,
            )
            return None

        res1 = _try_place(deco1, name1, r1, bounds1)
        if res1 is None:
            return None
        pos1, ori1 = res1
        res2 = _try_place(deco2, name2, r2, bounds2, avoid_pos=pos1, avoid_r=r1)
        if res2 is None:
            return None
        pos2, ori2 = res2

        # === Export ===
        axes_origin, axes_rotation = table.get_axes()
        rel1 = to_axes(pos1, ori1, axes_origin=axes_origin, axes_rotation=axes_rotation)
        rel2 = to_axes(pos2, ori2, axes_origin=axes_origin, axes_rotation=axes_rotation)

        export = {
            "on_table_deco_1": {
                "name": name1,
                "directory": dir1,
                "translation": rel1[0].tolist(),
                "orientation": rel1[1].tolist(),
                "reference": "table",
            },
            "on_table_deco_2": {
                "name": name2,
                "directory": dir2,
                "translation": rel2[0].tolist(),
                "orientation": rel2[1].tolist(),
                "reference": "table",
            },
        }

        return [deco1, deco2], export

    @classmethod
    def place_in_shelf_space(
        cls,
        env: StudyRoomEnv,
        space: ShelfSpace,
    ) -> dict | None:
        """Place a generic on-shelf decoration (no books)."""
        deco, src, asset_name = cls.get_for_on_shelf(is_bookend=False, suffix="1")

        deco_r = cls._FIT_R
        if (deco.size_y + deco_r) > space.width or (deco.size_z + deco_r) > space.height:
            cls.LOGGER.info(
                "[place_in_shelf_space] deco too large: (w=%.3f,h=%.3f) > space(w=%.3f,h=%.3f)",
                deco.size_y,
                deco.size_z,
                space.width,
                space.height,
            )
            return None

        axes_origin, axes_rotation = space.get_axes()
        orientation = axes_rotation.as_quat(scalar_first=True)

        half_space = space.depth * 0.5
        half_obj = deco.size_x * 0.5
        front_gap = random.uniform(
            SmallDecorationPlacer._SHELF_FRONT_GAP_MIN,
            SmallDecorationPlacer._SHELF_FRONT_GAP_MAX,
        )
        x_local = half_space - half_obj - front_gap
        z_local = -space.height * 0.5 + SmallDecorationPlacer._DROP_OFFSET_Z
        local = np.array([x_local, 0.0, z_local], dtype=float)
        position = axes_origin + axes_rotation.apply(local)

        env.add_or_set_object(deco, position, orientation)
        final_pos, final_ori = deco.get_world_pose()

        cls.LOGGER.info(
            "[place_in_shelf_space] placed '%s' at (%.3f, %.3f, %.3f)",
            deco.name,
            final_pos[0],
            final_pos[1],
            final_pos[2],
        )

        return {
            "on_shelf_deco_1": {
                "name": asset_name,
                "directory": src,
                "position": final_pos.tolist(),
                "orientation": final_ori.tolist(),
            }
        }

    @classmethod
    def get_for_on_shelf(
        cls, is_bookend: bool = False, suffix: str = "1"
    ) -> tuple[RigidDecoration, str, str]:
        """Load one shelf decoration asset for later placement."""
        tag_constraints = ["shelf_bookend"] if is_bookend else ["on_shelf"]
        key = AssetLoader.choose_decoration(all_tags=tag_constraints)
        asset_name, dir_path = AssetLoader.get_decoration(key)
        deco_id = f"on_shelf_deco_{suffix}"
        deco = cls._load_decoration(
            key=f"on_shelf_{suffix}", name=deco_id, dir_path=dir_path, is_rigid=True
        )
        assert isinstance(deco, RigidDecoration)
        cls.LOGGER.info(
            "[SmallDecorationPlacer.get_for_on_shelf] key=%s name=%s dir=%s tags=%s",
            key,
            asset_name,
            dir_path,
            tag_constraints,
        )
        return deco, dir_path, asset_name

    @classmethod
    def place_bookend_in_shelf_space(
        cls,
        env: StudyRoomEnv,
        space: ShelfSpace,
    ) -> dict | None:
        """Place a shelf bookend (no books)."""
        warnings.warn(
            "place_bookend_in_shelf_space is deprecated; use get_for_on_shelf + placement helpers instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        deco, src, asset_name = cls.get_for_on_shelf(is_bookend=True, suffix="1")

        ref_rotation = axes_to_rotation(space.facing, np.array([0.0, 0.0, 1.0]))
        if deco.size_y > deco.size_x:
            extra_rot = R.from_euler("Z", 90, degrees=True)
            ref_rotation = extra_rot * ref_rotation
        orientation = ref_rotation.as_quat(scalar_first=True)
        position, _ = space.get_world_pose()
        position[2] = (
            position[2] - space.height / 2.0 + SmallDecorationPlacer._DROP_OFFSET_Z
        )
        env.add_or_set_object(deco, position, orientation)
        final_pos, final_ori = deco.get_world_pose()

        cls.LOGGER.info(
            "[place_bookend_in_shelf_space] placed '%s' at (%.3f, %.3f, %.3f)",
            deco.name,
            final_pos[0],
            final_pos[1],
            final_pos[2],
        )

        return {
            "on_shelf_deco_1": {
                "name": asset_name,
                "directory": src,
                "position": final_pos.tolist(),
                "orientation": final_ori.tolist(),
            }
        }


class LargeDecorationPlacer:
    """Place large decorations around the table or shelf."""

    _DECO_PATH = {
        "table_back": "/World/Objects/table_back_deco",
        "shelf_aside": "/World/Objects/shelf_aside_deco",
    }
    _TABLE_BACK_MARGIN = 0.5
    _TABLE_FACING_SIDE_MARGIN = 0.5
    _TABLE_BEHIND_MIN_GAP = 1.0
    _TABLE_FACING_MIN_GAP = 0.8
    _TABLE_BEHIND_WALL_CLEARANCE = 0.2
    _TABLE_BACK_MAX_X = 2.0
    _SHELF_ASIDE_SIDE_OFFSET = 0.1
    _SHELF_ASIDE_YAW_CHOICES_DEG = (-15, 15)
    _EDGE_BIAS = 0.7
    _YAW_PREFERRED_MIN_DEG = 15.0
    _YAW_PREFERRED_MAX_DEG = 45.0
    _YAW_PREFERRED_PROB = 0.8
    _YAW_TRIALS_PER_XY = 24
    _PLACEMENT_SAFETY_CAP = 5000
    _AABB_EPS = 1e-3
    _INTERVAL_EPS = 1e-5
    _WIDTH_EPS = 1e-6
    _COORD_EPS = 1e-9
    _YAW_ALIGN_TOL_DEG = 1e-3

    @classmethod
    def load_decoration(
        cls,
        name: str,
        dir_path: str,
        is_rigid: bool = True,
        deco_type: str = "table_back",
    ) -> RigidDecoration | FixedDecoration:
        """Load a decoration USD and instantiate a sim object."""
        usd_path, config = RigidDecoration.load_config_from_directory(dir_path)
        if is_rigid:
            deco = RigidDecoration(
                name=name,
                prim_path=cls._DECO_PATH[deco_type],
                usd_path=usd_path,
                config=config,
            )
        else:
            deco = FixedDecoration(
                name=name,
                prim_path=cls._DECO_PATH[deco_type],
                usd_path=usd_path,
                config=config,
            )
        return deco

    @classmethod
    def _build_behind_table_rect(
        cls,
        *,
        table_pos: np.ndarray,
        table_size_x: float,
        table_size_y: float,
        rad_xy: float,
        room_x_half: float,
        room_y_half: float,
    ) -> tuple[float, float, float, float]:
        """Build the behind-table placement rectangle."""
        xmin = table_pos[0] + table_size_x / 2.0 + cls._TABLE_BEHIND_MIN_GAP + rad_xy
        xmax = min(room_x_half - rad_xy, cls._TABLE_BACK_MAX_X)
        ymin_raw = table_pos[1] - table_size_y / 2.0 - cls._TABLE_BACK_MARGIN
        ymax_raw = table_pos[1] + table_size_y / 2.0 + cls._TABLE_BACK_MARGIN
        ymin = max(
            ymin_raw,
            -room_y_half + cls._TABLE_BEHIND_WALL_CLEARANCE + rad_xy,
        )
        ymax = min(
            ymax_raw,
            room_y_half - cls._TABLE_BEHIND_WALL_CLEARANCE - rad_xy,
        )
        if xmax <= xmin:
            xmin = xmax - cls._AABB_EPS
        if ymax <= ymin:
            ymin = ymax - cls._AABB_EPS
        return (xmin, ymin, xmax, ymax)

    @classmethod
    def _build_facing_table_rect(
        cls,
        *,
        table_pos: np.ndarray,
        table_size_x: float,
        rad_xy: float,
        min_gap: float,
        room_x_half: float,
        room_y_half: float,
    ) -> tuple[float, float, float, float]:
        """Build the front-of-table placement rectangle."""
        xmin = table_pos[0] + table_size_x / 2.0 + min_gap + rad_xy
        xmax = room_x_half - rad_xy
        ymin = -room_y_half + rad_xy + cls._TABLE_FACING_SIDE_MARGIN
        ymax = room_y_half - rad_xy - cls._TABLE_FACING_SIDE_MARGIN
        if xmax <= xmin:
            xmin = xmax - cls._AABB_EPS
        if ymax <= ymin:
            ymin = ymax - cls._AABB_EPS
        return (xmin, ymin, xmax, ymax)

    @classmethod
    def cut_by_window(
        cls,
        env: StudyRoomEnv,
        trans_rect: tuple[float, float, float, float],
        rad_xy: float,
    ) -> tuple[float, float, float, float]:
        """Trim the placement rectangle so it does not overlap the window wall."""
        window = env.get_object("window")
        if window is None or not isinstance(window, SingleRigidObject):
            return trans_rect
        window_pos, _ = window.prim.get_world_pose()
        window_hw = window.get_obb().half_extent[1]
        if window_pos[1] > 0:
            trans_rect = (
                trans_rect[0],
                trans_rect[1],
                trans_rect[2],
                min(trans_rect[3], window_pos[1] - window_hw - rad_xy),
            )
        else:
            trans_rect = (
                trans_rect[0],
                max(trans_rect[1], window_pos[1] + window_hw + rad_xy),
                trans_rect[2],
                trans_rect[3],
            )
        return trans_rect

    @classmethod
    def place_behind_table(
        cls, env: StudyRoomEnv, target: str, condition: Callable | None = None
    ) -> tuple[FixedDecoration, dict[str, dict]]:
        """Place a decoration behind the table."""
        # Pick an asset (standalone + user target tag)
        key = AssetLoader.choose_decoration(all_tags=["standalone", target])
        name, dir_path = AssetLoader.get_decoration(key)
        deco = cls.load_decoration(
            name=name, dir_path=dir_path, is_rigid=False, deco_type="table_back"
        )

        # Room / table info
        table = env.table
        table_pos = table.prim.get_world_pose()[0]
        rad_xy = math.sqrt(deco.size_x * deco.size_x + deco.size_y * deco.size_y) / 2.0

        room_x_half = env._ROOM_SPAN_X / 2.0
        room_y_half = env._ROOM_SPAN_Y / 2.0

        trans_rect = cls._build_behind_table_rect(
            table_pos=table_pos,
            table_size_x=table.size_x,
            table_size_y=table.size_y,
            rad_xy=rad_xy,
            room_x_half=room_x_half,
            room_y_half=room_y_half,
        )
        trans_rect = cls.cut_by_window(env, trans_rect, rad_xy)

        # Focus segment = table back edge (vertical segment on +X edge)
        focus_seg = (
            (table_pos[0] + table.size_x / 2.0, table_pos[1] - table.size_y / 2.0),
            (table_pos[0] + table.size_x / 2.0, table_pos[1] + table.size_y / 2.0),
        )

        # Run edge-based placement to get world pose (no env._init_info)
        world_pos, world_ori = cls._edge_biased_placement(
            env=env,
            trans_rect=trans_rect,
            focus_seg=focus_seg,
            condition=condition,
            name="LargeDecorationBehindTable",
        )

        # Apply pose to the object and step once to commit
        deco.prim.set_world_pose(world_pos, world_ori)
        env.step()

        # Collect table-relative pose for serialization
        axes_origin, axes_rotation = table.get_axes()
        rel_pos, rel_quat = to_axes(
            world_pos,
            world_ori,
            axes_origin=axes_origin,
            axes_rotation=axes_rotation,
        )
        return deco, {
            "table_back_deco": {
                "name": name,
                "directory": dir_path,
                "translation": rel_pos.tolist(),
                "orientation": rel_quat.tolist(),
                "reference": "table",
            }
        }

    @classmethod
    def place_facing_table(
        cls, env: StudyRoomEnv, condition: Callable | None = None
    ) -> tuple[FixedDecoration, dict[str, dict]]:
        """Place a directed decoration facing the table."""
        key = AssetLoader.choose_decoration(all_tags=["standalone", "directed"])
        name, dir_path = AssetLoader.get_decoration(key)
        deco = cls.load_decoration(
            name=name, dir_path=dir_path, is_rigid=False, deco_type="table_back"
        )

        table = env.table
        table_pos = table.prim.get_world_pose()[0]
        rad_xy = max(deco.size_x, deco.size_y) / 2

        room_x_half = env._ROOM_SPAN_X / 2
        room_y_half = env._ROOM_SPAN_Y / 2

        trans_rect = cls._build_facing_table_rect(
            table_pos=table_pos,
            table_size_x=table.size_x,
            rad_xy=rad_xy,
            min_gap=cls._TABLE_FACING_MIN_GAP,
            room_x_half=room_x_half,
            room_y_half=room_y_half,
        )
        trans_rect = cls.cut_by_window(env, trans_rect, rad_xy)

        # Focus segment = table back edge (consistent target)
        focus_seg = (
            (table_pos[0] + table.size_x / 2.0, table_pos[1] - table.size_y / 2.0),
            (table_pos[0] + table.size_x / 2.0, table_pos[1] + table.size_y / 2.0),
        )

        # Run yaw-first placement to get world pose
        world_pos, world_ori = cls._yaw_first_placement(
            env=env,
            trans_rect=trans_rect,
            focus_seg=focus_seg,
            condition=condition,
            name="LargeDecorationFacingTable",
        )

        # Apply pose and step
        deco.prim.set_world_pose(world_pos, world_ori)
        env.step()

        axes_origin, axes_rotation = table.get_axes()
        rel_pos, rel_quat = to_axes(
            world_pos,
            world_ori,
            axes_origin=axes_origin,
            axes_rotation=axes_rotation,
        )
        return deco, {
            "table_back_deco": {
                "name": name,
                "directory": dir_path,
                "translation": rel_pos.tolist(),
                "orientation": rel_quat.tolist(),
                "reference": "table",
            }
        }

    @classmethod
    def place_shelf_aside(
        cls, env: StudyRoomEnv, side_offset_threshold: float | None = None
    ) -> tuple[RigidDecoration, dict[str, dict]]:
        """Place one decoration beside the shelf."""
        key = AssetLoader.choose_decoration(all_tags=["shelf_side"])
        name, dir_path = AssetLoader.get_decoration(key)
        deco = cls.load_decoration(
            name=name, dir_path=dir_path, is_rigid=True, deco_type="shelf_aside"
        )
        assert isinstance(deco, RigidDecoration)

        shelf = env.shelf
        axes_origin, axes_rotation = shelf.get_axes()
        if side_offset_threshold is None:
            side_offset_threshold = cls._SHELF_ASIDE_SIDE_OFFSET

        side = random.choice(["left", "right"])

        # (shelf-local X) offset
        deco_local_x = deco.size_x / 2.0 - shelf.depth / 2.0
        deco_local_y = deco.size_y / 2.0 + side_offset_threshold + shelf.width / 2
        if side == "right":
            deco_local_y = -deco_local_y
        local_trans = np.array([deco_local_x, deco_local_y, 0], dtype=float)
        world_pos = axes_origin + axes_rotation.apply(local_trans)

        # Apply pose and let physics settle once.
        deco.prim.set_world_pose(world_pos, [1, 0, 0, 0])
        env.step()

        # After step, fetch final (in case physics adjusts)
        final_deco_pos, final_deco_ori = deco.get_world_pose()

        rel_pos, _ = to_axes(
            final_deco_pos,
            final_deco_ori,
            axes_origin=axes_origin,
            axes_rotation=axes_rotation,
        )
        yaw = random.choice(cls._SHELF_ASIDE_YAW_CHOICES_DEG)
        yaw_rot = R.from_euler("XYZ", [0, 0, yaw], degrees=True)
        rel_quat = yaw_rot.as_quat(scalar_first=True)

        return deco, {
            "shelf_aside_deco": {
                "name": name,
                "directory": dir_path,
                "translation": rel_pos.tolist(),
                "orientation": rel_quat.tolist(),
                "reference": "shelf",
                "side": side,
            }
        }

    @classmethod
    def _edge_biased_placement(
        cls,
        env: "StudyRoomEnv",
        trans_rect: tuple[float, float, float, float],
        focus_seg: tuple[tuple[float, float], tuple[float, float]],
        condition: Callable[[np.ndarray, np.ndarray, float], bool] | None,
        name: str = "EdgeBiasedPlacer",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a pose by picking XY first and yaw second."""

        def wrap_deg(a: float) -> float:
            return ((a + 180.0) % 360.0) - 180.0

        def yaw_between(p: np.ndarray, q: np.ndarray) -> float:
            return wrap_deg(
                math.degrees(math.atan2(float(q[1] - p[1]), float(q[0] - p[0])))
            )

        def yaw_interval_to_seg(
            origin_xy: np.ndarray, seg: tuple[tuple[float, float], tuple[float, float]]
        ) -> list[tuple[float, float]]:
            a1 = yaw_between(origin_xy, np.array(seg[0], dtype=float))
            a2 = yaw_between(origin_xy, np.array(seg[1], dtype=float))
            diff = wrap_deg(a2 - a1)
            if diff >= 0:
                lo, hi = a1, a1 + diff
            else:
                lo, hi = a2, a2 - diff
            lo, hi = wrap_deg(lo), wrap_deg(hi)
            return [(lo, hi)] if lo <= hi else [(lo, 180.0), (-180.0, hi)]

        def sample_edge_xy(aabb: tuple[float, float, float, float]) -> np.ndarray:
            xmin, ymin, xmax, ymax = aabb
            assert xmax >= xmin and ymax >= ymin, f"[{name}] Bad AABB: {aabb}"
            w = max(cls._COORD_EPS, xmax - xmin)
            band = max(cls._WIDTH_EPS, 0.2 * w * (1.0 + cls._EDGE_BIAS))
            if random.random() < 0.5:
                x = random.uniform(xmin, min(xmin + band, xmax))
            else:
                x = random.uniform(max(xmax - band, xmin), xmax)
            y = random.uniform(ymin, ymax)
            return np.array([x, y], dtype=float)

        tries = 0
        while tries < cls._PLACEMENT_SAFETY_CAP:
            tries += 1
            deco_xy = sample_edge_xy(trans_rect)
            intervals = yaw_interval_to_seg(deco_xy, focus_seg)

            for prefer in (True, False):
                for _ in range(cls._YAW_TRIALS_PER_XY):
                    lo, hi = random.choice(intervals)
                    if hi - lo < cls._INTERVAL_EPS:
                        continue
                    _ = random.uniform(lo, hi)

                    # random target point on focus segment to "look at"
                    (x1, y1), (x2, y2) = focus_seg
                    t = random.random()
                    hit = np.array(
                        [x1 * (1 - t) + x2 * t, y1 * (1 - t) + y2 * t], dtype=float
                    )

                    yaw_real = yaw_between(deco_xy, hit)
                    if prefer and abs(yaw_real) < cls._YAW_PREFERRED_MIN_DEG:
                        continue
                    if condition is not None and prefer:
                        if not condition(deco_xy, hit, yaw_real):
                            continue

                    world_pos = np.array(
                        [deco_xy[0], deco_xy[1], 0],
                        dtype=float,
                    )
                    world_quat = R.from_euler("Z", yaw_real, degrees=True).as_quat(
                        scalar_first=True
                    )
                    return world_pos, world_quat

        raise RuntimeError(
            f"{name}: no solution within safety cap {cls._PLACEMENT_SAFETY_CAP}"
        )

    @classmethod
    def _yaw_first_placement(
        cls,
        env: StudyRoomEnv,
        trans_rect: tuple[float, float, float, float],
        focus_seg: tuple[tuple[float, float], tuple[float, float]],
        condition: Callable[[np.ndarray, np.ndarray, float], bool] | None,
        name: str = "YawFirstPlacer",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a pose by picking yaw first and solving the lateral offset."""
        xmin, ymin, xmax, ymax = trans_rect
        assert xmax >= xmin and ymax >= ymin, f"[{name}] Bad AABB: {trans_rect}"

        def wrap_deg(a: float) -> float:
            """Wrap angle into [-180,180) degrees."""
            return ((a + 180.0) % 360.0) - 180.0

        def sample_preferred_yaw_deg() -> float:
            """Sample a yaw offset with a preferred front-facing band."""
            if random.random() < cls._YAW_PREFERRED_PROB:
                span = random.uniform(
                    cls._YAW_PREFERRED_MIN_DEG, cls._YAW_PREFERRED_MAX_DEG
                )
                return span if random.random() < 0.5 else -span
            return random.uniform(-180.0, 180.0)

        def sample_focus_on_seg(seg):
            """Uniformly sample a point on the given focus segment."""
            (x1, y1), (x2, y2) = seg
            t = random.random()
            return np.array([x1 * (1 - t) + x2 * t, y1 * (1 - t) + y2 * t], dtype=float)

        def yaw_between(p: np.ndarray, q: np.ndarray) -> float:
            """Return wrapped yaw angle from p -> q in degrees."""
            return wrap_deg(
                math.degrees(math.atan2(float(q[1] - p[1]), float(q[0] - p[0])))
            )

        tries = 0
        while tries < cls._PLACEMENT_SAFETY_CAP:
            tries += 1

            # --- 1) Sample yaw offset around -X base direction ---
            yaw_offset = sample_preferred_yaw_deg()
            yaw_deg = wrap_deg(180.0 + yaw_offset)  # -X base + offset (±15~45°)

            # --- 2) Sample a random x position behind table (within AABB) ---
            x_d = random.uniform(xmin, xmax)
            focus_xy = sample_focus_on_seg(focus_seg)
            x_f, y_f = float(focus_xy[0]), float(focus_xy[1])

            dx = x_f - x_d
            if abs(dx) < cls._COORD_EPS:
                continue

            # tan(theta) is pi-periodic; ensure we keep the branch whose
            # heading has the same X-direction sign as (focus_x - deco_x).
            cos_yaw = math.cos(math.radians(yaw_deg))
            if dx * cos_yaw <= 0:
                continue

            # --- 3) Back-solve y_d so that line to focus has the desired yaw ---
            tan_yaw = math.tan(math.radians(yaw_deg))
            y_d = y_f - tan_yaw * dx

            # --- 4) Check bounds ---
            if not (ymin <= y_d <= ymax):
                continue

            deco_xy = np.array([x_d, y_d], dtype=float)
            yaw_real = yaw_between(deco_xy, focus_xy)
            if abs(wrap_deg(yaw_real - yaw_deg)) > cls._YAW_ALIGN_TOL_DEG:
                continue

            # --- 5) optional condition check ---
            if condition is not None and abs(yaw_offset) >= cls._YAW_PREFERRED_MIN_DEG:
                if not condition(deco_xy, focus_xy, yaw_real):
                    continue

            # --- 6) Build world pose ---
            world_pos = np.array([deco_xy[0], deco_xy[1], 0], dtype=float)
            world_quat = R.from_euler("Z", yaw_real, degrees=True).as_quat(
                scalar_first=True
            )

            return world_pos, world_quat

        raise RuntimeError(
            f"{name}: no solution within safety cap {cls._PLACEMENT_SAFETY_CAP}"
        )
