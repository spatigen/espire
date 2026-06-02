"""Table book placement helpers and heuristics."""
import os
import random
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.app.synthesis.utils import (
    BORDER_THRESHOLD,
    BookendUtil,
    SUPPORTER_LENGTH_LIMIT,
    are_quaternions_close,
    check_flat_angle,
    check_z_angle,
    estimate_supporter,
    is_far_enough,
    is_object_stable,
    make_placeholder,
    make_pose,
    on_table_check,
)
from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.book import Book
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.geometry.spatial_transform import (
    OrientedBBox,
    from_axes_to_world,
    obb_to_obb,
)
from espire.simulation.utils.geometry.surface_placement import (
    SupportSurfaceGrid,
    SurfacePlacementPlanner,
)
from espire.utils.logger import get_logger
from espire.utils.path import get_assets_path

try:
    from isaacsim.core.utils.prims import delete_prim
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


# Book placement calculation constants
SIMULATION_STEPS = 20
LIN_VEL_THRESHOLD = 0.02
ANG_VEL_THRESHOLD = 0.05

# Table placement constants
TABLE_X_MARGIN = 0.1
TABLE_Y_MARGIN = 0.2
TABLE_Z_TOL = 0.01
DROP_OFFSET = 0.015
DECO_DIST_TH = 0.005  # min clearance to decorations (temporary 5mm)


def build_book_entry(
    book_path: str,
    size_tuple: tuple[float, float, float],
    position: list[float],
    orientation: list[float],
    metadata: dict | None = None,
) -> dict:
    """Construct standardized dictionary entry for a placed book.

    Creates a complete book placement record with all necessary information
    for scene serialization and reconstruction. Includes asset information,
    dimensions, transform data, and optional metadata.

    Args:
        book_path: Full path to book asset file
        size_tuple: Book dimensions as (height, width, thickness) in meters
        position: World position as [x, y, z]
        orientation: World orientation as [w, x, y, z] quaternion
        metadata: Additional metadata dictionary (e.g., placement type)
    Returns:
        Dictionary with book placement data

    Note:
        Converts absolute asset path to relative path from assets directory.
        Includes standard fields (directory, size, position, orientation)
        plus any additional metadata. Supporters information is automatically
        added to metadata for consistency.
    """
    rel_path = Path(book_path).relative_to(get_assets_path()).as_posix()
    height, width, thickness = size_tuple

    entry = {
        "directory": rel_path,
        "size": {
            "height": height,
            "width": width,
            "thickness": thickness,
        },
        "position": position,
        "orientation": orientation,
    }
    # Merge metadata (like "_xxx"), maintaining the style
    if metadata is not None:
        entry.update(metadata)
    return entry


class TablePlacer:
    """Static utility class for placing books on table surfaces.

    Provides methods to place books in different orientations on table surfaces
    including horizontal dropping, tilted placement, and vertical placement.
    Handles collision detection, orientation optimization, and supporter generation.
    """

    LOGGER = get_logger(__qualname__)

    @staticmethod
    def try_place_book(
        book: Book,
        poses: list[
            tuple[tuple[float, float, float], tuple[float, float, float, float]]
        ],
        surface: SupportSurfaceGrid,
        max_retry: int,
        placed: dict | None = None,
        relax: bool = False,
        make_support: bool = False,
        using_flat_bookend: bool = False,
        bookend_choice: tuple[str, str, dict] | None = None,
        need_placeholder: bool = True,
        deco_obbs: list[OrientedBBox] | None = None,
    ) -> tuple[tuple[list[float], list[float]], list[dict]] | None:
        """Attempt to place a book with fixed physics steps and logging-only failure reasons."""
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

        if not book._initialized:
            book.initialize()

        # Cache table axes for conversions
        axes_origin, axes_rotation = env.table.get_axes()

        def near_border(entry: dict, target: np.ndarray) -> bool:
            # Support both world-space "position" and table-axes "translation"
            if "position" in entry:
                x, y = entry["position"][0], entry["position"][1]
            else:
                pos, _ = from_axes_to_world(
                    np.array(entry["translation"]),
                    axes_origin=axes_origin,
                    axes_rotation=axes_rotation,
                )
                x, y = pos[0], pos[1]
            return (abs(x - target[0]) < BORDER_THRESHOLD[0]) or (
                abs(y - target[1]) < BORDER_THRESHOLD[1]
            )

        # Deduplicate and shuffle poses to avoid repeatedly hitting bad ones
        poses = list({(tuple(np.round(p, 5)), tuple(np.round(o, 6))) for p, o in poses})
        random.shuffle(poses)

        # Local counters only for logging (not returned, not persisted)
        tries = 0
        cnt_no_pose = 0
        cnt_supporter_invalid = 0
        cnt_phys_unstable = 0
        cnt_below_height = 0
        cnt_posture_mismatch = 0
        cnt_near_border = 0
        cnt_out_table = 0
        cnt_deco_conflict = 0

        # Reject placements too close to decorations (book and bookend).
        def _deco_conflict(book_obj: Book, bookend_obj: UsdObject | None) -> bool:
            if not deco_obbs:
                return False
            obb_list = [book_obj.get_obb()]
            if bookend_obj is not None:
                obb_list.append(bookend_obj.get_obb())
            for obb in obb_list:
                for deco_obb in deco_obbs:
                    is_overlap, dist = obb_to_obb(obb, deco_obb)
                    if is_overlap or (not np.isfinite(dist)) or dist < DECO_DIST_TH:
                        # XXX debug deco conflict start
                        book_name = getattr(book_obj, "name", "unknown")
                        bookend_name = (
                            getattr(bookend_obj, "name", None)
                            if bookend_obj is not None
                            else None
                        )
                        deco_center = (
                            np.round(deco_obb.center, 4).tolist()
                            if hasattr(deco_obb, "center")
                            else None
                        )
                        TablePlacer.LOGGER.info(
                            "[deco_conflict] book=%s bookend=%s overlap=%s dist=%s deco_center=%s",
                            book_name,
                            bookend_name,
                            is_overlap,
                            dist,
                            deco_center,
                        )
                        # XXX debug deco conflict end
                        return True
            return False

        # Try up to max_retry candidates
        for _ in range(max_retry):
            if not poses:
                cnt_no_pose += 1
                break

            chosen_pos, chosen_ori = poses.pop()
            tries += 1

            supporter_config = None
            supporter_prim_paths: list[str] = []
            can_place = True
            bookend = None

            # 1) optional supporter creation
            if make_support:
                if using_flat_bookend:
                    directory, usd_path, config = BookendUtil.get_a_flat()
                    _ = max(
                        TablePlacer._FLAT_OFFSET, config["Bookend"]["Size"]["Height"]
                    ) + DECO_DIST_TH
                    pos = [
                        chosen_pos[0],
                        chosen_pos[1],
                        env.table.height + TABLE_Z_TOL,
                    ]

                    rot = R.from_quat(chosen_ori, scalar_first=True)
                    scale = (1.0, 1.0, 1.0)
                    bookend, supporter_config = BookendUtil.set_in_scene(
                        book.name,
                        pos,
                        rot,
                        scale,
                        usd_path,
                        config,
                        directory,
                        veritical_offset=TABLE_Z_TOL,
                    )
                    supporter_prim_paths.append(bookend.prim_path)

                else:
                    book.prim.set_world_pose(chosen_pos, chosen_ori)
                    if bookend_choice is None:
                        directory, usd_path, config = BookendUtil.get_a_tilted()
                    else:
                        directory, usd_path, config = bookend_choice
                    size_config = config["Bookend"]["Size"]
                    pos, rot, scale = estimate_supporter(book, size_config)
                    book.prim.set_world_pose([0, 0, 0])

                    if BookendUtil.check_validness(
                        config, pos, rot, scale, surface, pose_anchor="support_face"
                    ):
                        bookend, supporter_config = BookendUtil.set_in_scene(
                            book.name,
                            pos,
                            rot,
                            scale,
                            usd_path,
                            config,
                            directory,
                            veritical_offset=TABLE_Z_TOL,
                            pose_anchor="support_face",
                        )
                        supporter_prim_paths.append(bookend.prim_path)
                    else:
                        cnt_supporter_invalid += 1
                        can_place = False

            if not can_place:
                # Clean up and continue
                env.stop_with_cacheing()
                for p in supporter_prim_paths:
                    delete_prim(p)
                env.play_and_recover()
                TablePlacer.LOGGER.debug(
                    "[place] supporter invalid for %s at pos=%s",
                    book.name,
                    chosen_pos,
                )
                continue

            # 2) Physics attempt
            pos = np.array(chosen_pos)
            pos[2] += 2 * TABLE_Z_TOL if bookend is not None else TABLE_Z_TOL
            env.add_or_set_object(book, pos, np.array(chosen_ori))
            for _ in range(SIMULATION_STEPS):
                env.world.step(render=False)
            env.step()

            final_pos, final_ori = book.prim.get_world_pose()

            # 3) Checks
            vel_fail = (not using_flat_bookend) and (not is_object_stable(env, book))
            if vel_fail:
                cnt_phys_unstable += 1

            border_fail = False
            if (surface is not None) and isinstance(placed, dict) and placed:
                border_fail = any(
                    near_border(v, np.array(final_pos)) for v in placed.values()
                )
                if border_fail:
                    cnt_near_border += 1

            height_fail = final_pos[2] < env.table.height - TABLE_Z_TOL
            if height_fail:
                cnt_below_height += 1

            if relax:
                posture_fail = not check_z_angle(final_ori, max_rad=np.deg2rad(60))
            elif using_flat_bookend:
                posture_fail = not check_flat_angle(
                    final_ori, min_rad=np.deg2rad(80)
                )
            else:
                posture_fail = not are_quaternions_close(final_ori, chosen_ori)
            if posture_fail:
                cnt_posture_mismatch += 1

            on_table_fail = not on_table_check(env, book, bookend)
            if on_table_fail:
                cnt_out_table += 1
            deco_fail = _deco_conflict(book, bookend)
            if deco_fail:
                cnt_deco_conflict += 1

            if not (
                vel_fail
                or border_fail
                or height_fail
                or posture_fail
                or on_table_fail
                or deco_fail
            ):
                # Success
                if need_placeholder:
                    make_placeholder(book)
                TablePlacer.LOGGER.debug(
                    "[place] success for %s at %s", book.name, final_pos
                )
                if supporter_config:
                    env.add_or_set_object(bookend)
                    return (final_pos.tolist(), final_ori.tolist()), [supporter_config]
                else:
                    return (final_pos.tolist(), final_ori.tolist()), []

            # 4) Failed attempt cleanup
            env.stop_with_cacheing()
            for p in supporter_prim_paths:
                delete_prim(p)
            env.play_and_recover()

            # Fine-grained failure logging per attempt
            TablePlacer.LOGGER.debug(
                "[place] fail_try name=%s pos=%s unstable=%s border=%s below=%s "
                "posture=%s deco_conflict=%s",
                book.name,
                np.round(final_pos, 4).tolist(),
                vel_fail,
                border_fail,
                height_fail,
                posture_fail,
                deco_fail,
            )

        # All attempts failed: print a one-line summary for quick grep
        TablePlacer.LOGGER.info(
            "[place] fail_summary name=%s tries=%s no_pose=%s supporter_invalid=%s "
            "phys_unstable=%s below_height=%s posture_mismatch=%s near_border=%s "
            "out_table=%s deco_conflict=%s",
            book.name,
            tries,
            cnt_no_pose,
            cnt_supporter_invalid,
            cnt_phys_unstable,
            cnt_below_height,
            cnt_posture_mismatch,
            cnt_near_border,
            cnt_out_table,
            cnt_deco_conflict,
        )

        # Remove failed book
        book.prim.set_world_pose([-100, 0, 0])
        return None

    @staticmethod
    def place_tilted_on_table(
        book: Book,
        book_path: str,
        surface: SupportSurfaceGrid,
        placed_books: dict,
        max_ori_attempts: int,
        max_place_attempts: int,
        extra_length_for_bookend: float | None = None,
        deco_obbs: list[OrientedBBox] | None = None,
    ) -> tuple[dict, list[dict]] | None:
        """Place a tilted book on the table surface.

        Args:
            book: Book object to place.
            book_path: Asset path for the book.
            surface: Placement grid for the table surface.
            placed_books: Existing placed-book metadata used for spacing checks.
            max_ori_attempts: Maximum orientation-sampling attempts.
            max_place_attempts: Maximum placement attempts per orientation.
            extra_length_for_bookend: Optional override for reserved bookend length.
            deco_obbs: Optional decoration OBBs used for collision filtering.

        Returns:
            Book metadata and supporter metadata on success, or None on failure.
        """
        planner = SurfacePlacementPlanner(min_obj_distance=BORDER_THRESHOLD)

        for _ in range(max_ori_attempts):
            bookend_choice = None
            extra_length = extra_length_for_bookend
            if extra_length is None:
                directory, usd_path, config = BookendUtil.get_a_tilted()
                bookend_choice = (directory, usd_path, config)
                size_config = config["Bookend"]["Size"]
                extra_length = min(
                    float(size_config["Length"]), SUPPORTER_LENGTH_LIMIT
                )
            size_xy, yaw_angle, orientation, dz, dx = make_pose(
                book, "tilting", extra_length
            )
            size_xy = (size_xy[0] + abs(dx), size_xy[1])  # Add extra length
            success, positions_2d = planner.place_rotated_box(
                surface, size_xy, yaw_angle
            )
            if not success or not positions_2d:
                continue

            # move back for set bookend
            x_dir = R.from_euler("Z", yaw_angle, degrees=True).apply([1, 0, 0])
            positions_2d = [
                (p[0] - dx * x_dir[0], p[1] - dx * x_dir[1], p[2]) for p in positions_2d
            ]

            # 2D -> 3D
            positions_3d = [
                tuple(np.array(p) + np.array([0, 0, dz])) for p in positions_2d
            ]

            # First filter by distance
            distant_ok = [p for p in positions_3d if is_far_enough(p, placed_books)]
            if not distant_ok:
                continue

            # Filtered placements
            filtered = []
            for p3 in distant_ok:
                if bookend_choice is not None:
                    try:
                        book.prim.set_world_pose(p3, orientation)
                        pos, rot, scale = estimate_supporter(book, size_config)
                    except Exception:
                        continue
                    finally:
                        book.prim.set_world_pose([0, 0, 0])
                    if not BookendUtil.check_validness(
                        config,
                        pos,
                        rot,
                        scale,
                        surface,
                        pose_anchor="support_face",
                    ):
                        continue
                filtered.append((p3, orientation))

            if not filtered:
                continue

            result = TablePlacer.try_place_book(
                book,
                filtered,
                surface,
                max_place_attempts,
                placed_books,
                make_support=True,
                relax=True,
                deco_obbs=deco_obbs,
                bookend_choice=bookend_choice,
            )
            if result is not None:
                pose, supporters = result
                pos_final, ori_final = pose
                entry = build_book_entry(
                    book_path,
                    (book.height, book.width, book.thickness),
                    pos_final,
                    ori_final,
                )
                return entry, supporters

        return None

    _FLAT_OFFSET = 0.15

    @staticmethod
    def place_flat_on_table(
        book: Book,
        book_path: str,
        surface: SupportSurfaceGrid,
        placed_books: dict,
        max_ori_attempts: int,
        max_place_attempts: int,
        deco_obbs: list[OrientedBBox] | None = None,
    ) -> tuple[dict, list[dict]] | None:
        """Place a flat book on the table surface.

        Args:
            book: Book object to place.
            book_path: Asset path for the book.
            surface: Placement grid for the table surface.
            placed_books: Existing placed-book metadata used for spacing checks.
            max_ori_attempts: Maximum orientation-sampling attempts.
            max_place_attempts: Maximum placement attempts per orientation.
            deco_obbs: Optional decoration OBBs used for collision filtering.

        Returns:
            Book metadata and supporter metadata on success, or None on failure.
        """
        planner = SurfacePlacementPlanner(min_obj_distance=BORDER_THRESHOLD)

        for _ in range(max_ori_attempts):
            size_xy, yaw_angle, orientation, dz, dx = make_pose(book, "horizontal", 0)
            TablePlacer.LOGGER.debug(
                "Try to make book %s flat with orientation %s, size %s, yaw %s, dz %s, dx %s",
                book_path,
                orientation,
                size_xy,
                yaw_angle,
                dz,
                dx,
            )
            _, _, flat_cfg = BookendUtil.get_a_flat()
            flat_offset = (
                max(TablePlacer._FLAT_OFFSET, flat_cfg["Bookend"]["Size"]["Height"])
                + DECO_DIST_TH
            )
            dz += flat_offset
            success, positions_2d = planner.place_rotated_box(
                surface, size_xy, yaw_angle
            )
            if not success or not positions_2d:
                TablePlacer.LOGGER.debug(
                    "Failed to place book %s flat because no position", book_path
                )
                continue
            # 2D -> 3D
            positions_3d = [
                tuple(np.array(p) + np.array([0, 0, dz])) for p in positions_2d
            ]

            # First filter by distance
            distant_ok = [p for p in positions_3d if is_far_enough(p, placed_books)]
            if not distant_ok:
                TablePlacer.LOGGER.debug(
                    "Failed to place book %s flat because too close", book_path
                )
                continue

            # Filtered placements
            filtered = []
            for p3 in distant_ok:
                filtered.append((p3, orientation))

            if not filtered:
                continue

            result = TablePlacer.try_place_book(
                book,
                filtered,
                surface,
                max_place_attempts,
                placed_books,
                make_support=True,
                using_flat_bookend=True,
                deco_obbs=deco_obbs,
            )
            if result is not None:
                pose, supporters = result
                pos_final, ori_final = pose
                entry = build_book_entry(
                    book_path,
                    (book.height, book.width, book.thickness),
                    pos_final,
                    ori_final,
                )
                return entry, supporters

        return None

    @staticmethod
    def place_vertical_on_table(
        book: Book,
        book_path: str,
        surface: SupportSurfaceGrid,
        placed_books: dict,
        max_ori_attempts: int,
        max_place_attempts: int,
        reference_prim=None,
        deco_obbs: list[OrientedBBox] | None = None,
    ) -> tuple[dict, list[dict]] | None:
        """Place a vertical book on the table surface.

        Args:
            book: Book object to place.
            book_path: Asset path for the book.
            surface: Placement grid for the table surface.
            placed_books: Existing placed-book metadata used for spacing checks.
            max_ori_attempts: Maximum orientation-sampling attempts.
            max_place_attempts: Maximum placement attempts per orientation.
            reference_prim: Optional prim used to bias placement.
            deco_obbs: Optional decoration OBBs used for collision filtering.

        Returns:
            Book metadata and supporter metadata on success, or None on failure.
        """
        planner = SurfacePlacementPlanner(min_obj_distance=BORDER_THRESHOLD)

        for _ in range(max_ori_attempts):
            size_xy, yaw_angle, orientation, dz, _ = make_pose(book, "vertical")
            success, positions_2d = planner.place_rotated_box(
                surface, size_xy, yaw_angle
            )
            if not success or not positions_2d:
                continue

            # 2D -> 3D
            positions_3d = [
                tuple(np.array(p) + np.array([0, 0, dz])) for p in positions_2d
            ]

            # First filter by distance
            distant_ok = [p for p in positions_3d if is_far_enough(p, placed_books)]
            if not distant_ok:
                continue

            # Filtered placements
            filtered = []
            for p3 in distant_ok:
                filtered.append((p3, orientation))

            if not filtered:
                continue

            result = TablePlacer.try_place_book(
                book,
                filtered,
                surface,
                max_place_attempts,
                placed_books,
                deco_obbs=deco_obbs,
            )
            if result is not None:
                pose, _ = result
                pos_final, ori_final = pose
                entry = build_book_entry(
                    book_path,
                    (book.height, book.width, book.thickness),
                    pos_final,
                    ori_final,
                )
                return entry, []

        return None
