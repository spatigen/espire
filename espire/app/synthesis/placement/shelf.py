"""Shelf book placement heuristics for cells and panels."""

import random
import math
from pathlib import Path
from typing import Literal
import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.simulation.env.core.object import SingleRigidObject
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.object.decoration import RigidDecoration
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.book import get_current_face_normal
from espire.simulation.utils.geometry.spatial_transform import (
    axes_to_axes,
    axes_to_rotation,
    point_to_obb,
)
from espire.utils.logger import get_logger
from espire.utils.path import get_assets_path


class ShelfPlacer:
    """Place books inside shelf cells and panels under FLU shelf axes."""

    LOGGER = get_logger(__qualname__)  # 新增

    _GAP = 0.008  # gap between books
    _PANEL_PILE_EXTRA_GAP = 0.05  # extra gap between piles on panel
    _MARGIN = 0.03  # margin on each side
    _BACK_CLEARANCE = 0.04  # keep objects at least 4cm from the back boundary
    _PANEL_FRONT_GAP_MIN = 0.03  # front edge gap at least 3cm
    _PANEL_FRONT_GAP_MAX = 0.08  # front edge gap at most 8cm
    _Z_OFFSET = 0.008  # raise initial placement
    _PANEL_DECO_YAW = 75.0  # max abs yaw for panel decorations
    _FIT_R = 0.02  # safety radius for size filters
    _HEIGHT_CAP = 0.2
    _TOP_CLEARANCE = 0.03  # extra headroom above book top
    _COLLISION_MARGIN = 0.002  # inflate thickness/width for safer placement
    _BOUND_EPS = 3e-3  # bottom overhang allowed
    _BOUND_MARGIN_Y = 2e-3  # low corners keep away from left/right bounds
    _BOUND_MARGIN_BACK = 2e-3  # all corners keep away from back bound
    _BOUND_MARGIN_UP = 2e-3  # all corners keep away from top bound
    _BOUND_OVERHANG_Y_HIGH = 1e-3  # high corners can overhang left/right
    _FRONT_OVERHANG = 0.02  # allow slight +X overhang (front is open)

    # -------------------- Step 1: enumerate feasible pose options --------------------
    PlaceOptions = Literal[
        "vertical_side",
        "vertical_fill",
        "spine_out_stacking",
        "bottom_out_stacking",
    ]

    _CELL_MODE_WEIGHTS = {
        "vertical_fill": 75.0,
        "vertical_side": 20.0,
        "spine_out_stacking": 5.0,
        "bottom_out_stacking": 0.0,
    }

    _PANEL_MODE_WEIGHTS = {
        "vertical_side": 80.0,
        "spine_out_stacking": 20.0,
        "bottom_out_stacking": 0.0,
    }

    _MAX_BOTTOM_OUT_BOOKS = 3

    @staticmethod
    def vertical_allowed_by_space(space: ShelfSpace) -> bool:
        """Check whether a shelf space fits vertical books.

        Args:
            space: Shelf space to validate.

        Returns:
            True if the space is tall enough for vertical placement.
        """
        return (float(space.height) - ShelfPlacer._MARGIN) > ShelfPlacer._HEIGHT_CAP

    @staticmethod
    def spine_out_allowed_by_space(space: ShelfSpace) -> bool:
        """Check whether a shelf space fits spine-out stacks.

        Args:
            space: Shelf space to validate.

        Returns:
            True if the space is wide enough for spine-out stacks.
        """
        return (float(space.width) - ShelfPlacer._MARGIN) > ShelfPlacer._HEIGHT_CAP

    @staticmethod
    def filter_feasible_modes_by_space(
        space: ShelfSpace, modes: list[PlaceOptions]
    ) -> list[PlaceOptions]:
        """Filter placement modes by shelf-space geometry.

        Args:
            space: Shelf space to validate against.
            modes: Candidate placement modes.

        Returns:
            Placement modes that fit the target shelf space.
        """
        if not modes:
            return []
        filtered: list[ShelfPlacer.PlaceOptions] = []
        for mode in modes:
            if mode in ("vertical_side", "vertical_fill"):
                if not ShelfPlacer.vertical_allowed_by_space(space):
                    continue
            if mode == "spine_out_stacking":
                if not ShelfPlacer.spine_out_allowed_by_space(space):
                    continue
            filtered.append(mode)
        return filtered

    @staticmethod
    def _weighted_choice(options: list[str], weight_map: dict[str, float]) -> str:
        """Pick one option with weights and redistribute missing mass."""
        if not options:
            raise ValueError("No options to choose from")

        known_weights = [weight_map.get(opt, 1.0) for opt in options]
        missing_total = sum(w for name, w in weight_map.items() if name not in options)
        if missing_total > 0.0:
            extra = missing_total / len(known_weights)
            known_weights = [w + extra for w in known_weights]

        return random.choices(options, weights=known_weights, k=1)[0]

    @staticmethod
    def _height_for_fit(book: Book) -> float:
        return (
            book.height
            + ShelfPlacer._FIT_R
            + ShelfPlacer._Z_OFFSET
            + ShelfPlacer._TOP_CLEARANCE
        )

    @staticmethod
    def _width_for_fit(book: Book) -> float:
        return (
            book.width + ShelfPlacer._FIT_R + ShelfPlacer._COLLISION_MARGIN
        )

    @staticmethod
    def _width_for_place(book: Book) -> float:
        return book.width + ShelfPlacer._COLLISION_MARGIN

    @staticmethod
    def _thickness_for_place(book: Book) -> float:
        return book.thickness + ShelfPlacer._COLLISION_MARGIN

    @staticmethod
    def enumerate_feasible_poses(
        cell: ShelfSpace,
        books: list[Book],
        *,
        include_vertical_fill: bool = True,
    ) -> list[PlaceOptions]:
        """Enumerate placement modes that fit the given books.

        Args:
            cell: Target shelf cell or panel.
            books: Books to evaluate together.
            include_vertical_fill: Whether to include vertical-fill mode.

        Returns:
            Placement modes that can fit the provided books.
        """
        max_r = ShelfPlacer._FIT_R
        max_height = max(ShelfPlacer._height_for_fit(b) for b in books)
        max_height_raw = max(b.height for b in books)
        max_width = max(ShelfPlacer._width_for_fit(b) for b in books)
        max_width_raw = max(ShelfPlacer._width_for_place(b) for b in books)
        total_thickness = (
            sum(ShelfPlacer._thickness_for_place(b) for b in books)
            + ShelfPlacer._GAP * (len(books) - 1)
            + ShelfPlacer._MARGIN * 2
            + max_r * 2
        )
        total_thickness_raw = (
            sum(ShelfPlacer._thickness_for_place(b) for b in books)
            + ShelfPlacer._GAP * (len(books) - 1)
            + ShelfPlacer._MARGIN * 2
        )

        opts = []

        if (
            (max_height < cell.height)
            and (max_width < cell.depth)
            and (total_thickness < cell.width)
        ):
            opts.append("vertical_side")

        if include_vertical_fill:
            usable_width = max(cell.width - ShelfPlacer._MARGIN * 2, 0.0)
            if any(
                (ShelfPlacer._height_for_fit(b) < cell.height)
                and (ShelfPlacer._width_for_fit(b) < cell.depth)
                and (ShelfPlacer._thickness_for_place(b) < usable_width)
                for b in books
            ):
                opts.append("vertical_fill")

        if (
            (total_thickness_raw < cell.height)
            and (max_width_raw < cell.depth)
            and (max_height_raw < cell.width)
        ):
            opts.append("spine_out_stacking")

        if (
            (total_thickness_raw < cell.height)
            and (max_height_raw < cell.depth)
            and (max_width_raw < cell.width)
            and (len(books) <= ShelfPlacer._MAX_BOTTOM_OUT_BOOKS)
        ):
            opts.append("bottom_out_stacking")

        if not opts:
            ShelfPlacer.LOGGER.info(
                "[enumerate_feasible_poses] no options. "
                "cell[h=%.3f,w=%.3f,d=%.3f], max_h=%.3f, max_w=%.3f, total_t=%.3f (gap incl, n=%d)",
                cell.height,
                cell.width,
                cell.depth,
                max_height,
                max_width,
                total_thickness,
                len(books),
            )
        return opts

    @staticmethod
    def _build_entry(books_with_sources: list[tuple[Book, str]]) -> dict[str, dict]:
        placed = {}
        for b, src in books_with_sources:
            pos, ori = b.get_world_pose()
            rel_path = Path(src).relative_to(get_assets_path()).as_posix()
            placed[b.name] = {
                "directory": rel_path,
                "position": pos.tolist(),
                "orientation": ori.tolist(),
            }
        return placed

    @staticmethod
    def _rot_align_to_space(
        book: Book, outer: BookFace, up: BookFace, space: ShelfSpace
    ):
        forward0 = get_current_face_normal(book, outer)
        up0 = get_current_face_normal(book, up)
        forward1 = space.facing
        up1 = np.array([0.0, 0.0, 1.0])
        return axes_to_axes(forward0, up0, forward1, up1)

    _SIMULATION_STEP = 30

    @staticmethod
    def _depth_offset(space_depth: float, obj_depth: float) -> float:
        """Choose a front-biased center while preserving back clearance."""
        half_space = space_depth * 0.5
        half_obj = obj_depth * 0.5

        back_margin = max(ShelfPlacer._MARGIN, ShelfPlacer._BACK_CLEARANCE)
        front_margin = ShelfPlacer._MARGIN

        min_center = -half_space + back_margin + half_obj
        max_center = half_space - front_margin - half_obj

        if min_center > max_center:
            return 0.0

        return float(np.clip(max_center, min_center, max_center))

    @staticmethod
    def _tilt_deg(q) -> float:
        q = np.asarray(q, dtype=float)
        q = q / np.linalg.norm(q)
        Rw = R.from_quat(q, scalar_first=True)
        up = Rw.apply([0.0, 0.0, 1.0])
        cosv = np.clip(np.dot(up, [0.0, 0.0, 1.0]) / np.linalg.norm(up), -1.0, 1.0)
        return np.degrees(np.arccos(cosv))

    @staticmethod
    def _pose_checks(
        exp_pos,
        exp_ori,
        fin_pos,
        fin_ori,
        is_horizontal: bool,
        tilt_tol: float | None = None,
    ):
        delta = np.abs(np.array(exp_pos) - np.array(fin_pos))
        tilt_delta = abs(
            ShelfPlacer._tilt_deg(exp_ori) - ShelfPlacer._tilt_deg(fin_ori)
        )

        pos_ok = all(delta[i] < 0.1 for i in range(3))
        if tilt_tol is None:
            tilt_tol = 10.0 if is_horizontal else 5.0
        ori_ok = tilt_delta < tilt_tol

        return pos_ok, ori_ok, delta, tilt_delta

    @staticmethod
    def _space_obb_check(
        space: ShelfSpace | None, obj: SingleRigidObject
    ) -> tuple[bool, bool, int]:
        if space is None:
            return True, True, 0

        space_obb = space.get_obb()
        obj_obb = obj.get_obb()

        center_inside, _ = point_to_obb(space_obb, obj_obb.center)
        axes_origin, axes_rotation = space.get_axes()
        half = np.array([space.depth, space.width, space.height], dtype=float) * 0.5
        bottom_overhang = ShelfPlacer._BOUND_EPS
        margin_y_low = ShelfPlacer._BOUND_MARGIN_Y
        margin_back = ShelfPlacer._BOUND_MARGIN_BACK
        margin_up = ShelfPlacer._BOUND_MARGIN_UP
        overhang_y_high = ShelfPlacer._BOUND_OVERHANG_Y_HIGH
        front_allow = ShelfPlacer._FRONT_OVERHANG

        outside_count = 0
        corners = obj_obb.get_corners()
        # Use world Z to find the lowest four corners (books can lean).
        z_vals = sorted(corner[2] for corner in corners)
        z_thresh = z_vals[3] if len(z_vals) >= 4 else z_vals[-1]
        z_eps = 1e-6
        for i, corner in enumerate(corners):
            local = axes_rotation.inv().apply(corner - axes_origin)
            # Apply side margin only to the lowest four corners in world Z.
            is_low = corner[2] <= z_thresh + z_eps
            violations: list[str] = []

            if local[0] < -half[0] + margin_back:
                violations.append(f"back:{local[0] + half[0]:.4f}")
            if local[0] > half[0] + front_allow:
                violations.append(f"front:{local[0] - half[0]:.4f}")
            if is_low:
                if local[1] < -half[1] + margin_y_low:
                    violations.append(f"right(-Y):{local[1] + half[1]:.4f}")
                if local[1] > half[1] - margin_y_low:
                    violations.append(f"left(+Y):{local[1] - half[1]:.4f}")
            else:
                if local[1] < -half[1] - overhang_y_high:
                    violations.append(f"right(-Y):{local[1] + half[1]:.4f}")
                if local[1] > half[1] + overhang_y_high:
                    violations.append(f"left(+Y):{local[1] - half[1]:.4f}")
            if local[2] < -half[2] - bottom_overhang:
                violations.append(f"bottom:{local[2] + half[2]:.4f}")
            if local[2] > half[2] - margin_up:
                violations.append(f"top:{local[2] - half[2]:.4f}")

            if violations:
                outside_count += 1
                ShelfPlacer.LOGGER.info(
                    "[bounds_corner] %s idx=%d world=(%.4f, %.4f, %.4f) "
                    "local=(%.4f, %.4f, %.4f) violations=%s",
                    getattr(obj, "name", "<obj>"),
                    i,
                    corner[0],
                    corner[1],
                    corner[2],
                    local[0],
                    local[1],
                    local[2],
                    ",".join(violations),
                )

        bounds_ok = outside_count == 0
        return bounds_ok, center_inside, outside_count

    @staticmethod
    def _validate_single(
        env: StudyRoomEnv,
        obj: SingleRigidObject,
        exp_pos,
        exp_ori,
        is_horizontal: bool,
        space: ShelfSpace | None = None,
    ) -> bool:
        traj: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
        fin_pos = fin_ori = None
        for i in range(ShelfPlacer._SIMULATION_STEP):
            env.world.step(render=False)
            cur_pos, cur_ori = obj.get_world_pose()
            delta_cur = np.abs(np.array(exp_pos) - np.array(cur_pos))
            signed_delta_cur = np.array(cur_pos) - np.array(exp_pos)
            tilt_cur = ShelfPlacer._tilt_deg(cur_ori)
            traj.append(
                (i + 1, np.array(cur_pos), delta_cur, signed_delta_cur, tilt_cur)
            )
            fin_pos, fin_ori = cur_pos, cur_ori

        if fin_pos is None or fin_ori is None:
            fin_pos, fin_ori = obj.get_world_pose()

        pos_ok, ori_ok, delta, tilt_delta = ShelfPlacer._pose_checks(
            exp_pos, exp_ori, fin_pos, fin_ori, is_horizontal
        )
        bounds_ok, center_ok, outside_count = ShelfPlacer._space_obb_check(space, obj)

        if not (pos_ok and ori_ok and bounds_ok):
            signed_delta = np.array(fin_pos) - np.array(exp_pos)
            ShelfPlacer.LOGGER.info(
                "[validate] %s pos_ok=%s (dx=%.4f, dy=%.4f, dz=%.4f, sdx=%.4f, sdy=%.4f, sdz=%.4f) "
                "ori_ok=%s (ang=%.2f deg) bounds_ok=%s center_ok=%s outside_corners=%d",
                getattr(obj, "name", "<obj>"),
                pos_ok,
                delta[0],
                delta[1],
                delta[2],
                signed_delta[0],
                signed_delta[1],
                signed_delta[2],
                ori_ok,
                tilt_delta,  # np.degrees(ang),
                bounds_ok,
                center_ok,
                outside_count,
            )
            for frame_idx, pos, delta_step, signed_step, tilt_step in traj:
                ShelfPlacer.LOGGER.info(
                    "[validate_trace] %s frame=%02d pos=(%.4f, %.4f, %.4f) "
                    "delta_exp=(%.4f, %.4f, %.4f) signed=(%.4f, %.4f, %.4f) tilt=%.2f",
                    getattr(obj, "name", "<obj>"),
                    frame_idx,
                    pos[0],
                    pos[1],
                    pos[2],
                    delta_step[0],
                    delta_step[1],
                    delta_step[2],
                    signed_step[0],
                    signed_step[1],
                    signed_step[2],
                    tilt_step,
                )

        return pos_ok and ori_ok and bounds_ok

    @staticmethod
    def _apply_batch_and_validate(
        env: StudyRoomEnv,
        placements: list[
            tuple[SingleRigidObject, np.ndarray, np.ndarray, bool, float | None]
        ],
        space: ShelfSpace | None = None,
    ) -> bool:
        """Apply batched poses, step the sim, and validate the results."""
        if not placements:
            return True

        # keep initialization ordering consistent with make_book -> env.add_or_set_object
        env.world.step(render=False)

        for obj, pos, ori, _, _ in placements:
            obj.initialize()
            obj.prim.set_world_pose(pos, ori)

        for _ in range(ShelfPlacer._SIMULATION_STEP):
            env.world.step(render=False)

        all_ok = True
        for obj, exp_pos, exp_ori, is_horizontal, tilt_tol in placements:
            fin_pos, fin_ori = obj.get_world_pose()
            pos_ok, ori_ok, delta, tilt_delta = ShelfPlacer._pose_checks(
                exp_pos, exp_ori, fin_pos, fin_ori, is_horizontal, tilt_tol
            )
            bounds_ok, center_ok, outside_count = ShelfPlacer._space_obb_check(
                space, obj
            )
            if not (pos_ok and ori_ok and bounds_ok):
                signed_delta = np.array(fin_pos) - np.array(exp_pos)
                ShelfPlacer.LOGGER.info(
                    "[validate_batch] %s pos_ok=%s (dx=%.4f, dy=%.4f, dz=%.4f, sdx=%.4f, sdy=%.4f, sdz=%.4f) "
                    "ori_ok=%s (ang=%.2f deg) bounds_ok=%s center_ok=%s outside_corners=%d",
                    getattr(obj, "name", "<obj>"),
                    pos_ok,
                    delta[0],
                    delta[1],
                    delta[2],
                    signed_delta[0],
                    signed_delta[1],
                    signed_delta[2],
                    ori_ok,
                    tilt_delta,
                    bounds_ok,
                    center_ok,
                    outside_count,
                )
                all_ok = False

        return all_ok

    @staticmethod
    def _place_vertical_in_cell(
        env: StudyRoomEnv,
        cell: ShelfSpace,
        books_with_sources: list[tuple[Book, str]],
    ):
        axes_origin, axes_rotation = cell.get_axes()
        side_sign = 1.0 if random.random() < 0.5 else -1.0
        offset = cell.width / 2 - ShelfPlacer._MARGIN
        max_width = max(
            (ShelfPlacer._width_for_place(b) for b, _ in books_with_sources),
            default=0.0,
        )
        depth_offset = ShelfPlacer._depth_offset(cell.depth, max_width)
        placements: list[
            tuple[SingleRigidObject, np.ndarray, np.ndarray, bool, float | None]
        ] = []
        for b, _ in books_with_sources:
            x_delta = depth_offset
            t_eff = ShelfPlacer._thickness_for_place(b)
            y_delta = offset - t_eff / 2
            z_delta = b.height / 2 - cell.height / 2 + ShelfPlacer._Z_OFFSET
            pos = (
                axes_rotation.apply([x_delta, side_sign * y_delta, z_delta])
                + axes_origin
            )
            rot = ShelfPlacer._rot_align_to_space(
                b, BookFace.SPINE, BookFace.TOP_EDGE, cell
            )
            ori = rot.as_quat(scalar_first=True)
            placements.append((b, pos, ori, False, None))
            offset = offset - t_eff - ShelfPlacer._GAP

        if not ShelfPlacer._apply_batch_and_validate(env, placements, space=cell):
            ShelfPlacer.LOGGER.info(
                "[vertical_in_cell] batch placement failed; will return None (books=%d)",
                len(books_with_sources),
            )
            return None

        return ShelfPlacer._build_entry(books_with_sources)

    @staticmethod
    def _place_vertical_fill_in_cell(
        env: StudyRoomEnv,
        cell: ShelfSpace,
        books_with_sources: list[tuple[Book, str]],
    ):
        axes_origin, axes_rotation = cell.get_axes()
        side_sign = 1.0 if random.random() < 0.5 else -1.0
        offset = cell.width / 2 - ShelfPlacer._MARGIN
        lower_bound = -cell.width / 2 + ShelfPlacer._MARGIN
        eligible: list[tuple[Book, str]] = []
        skipped: list[tuple[Book, str]] = []
        for b, src in books_with_sources:
            if (ShelfPlacer._height_for_fit(b) < cell.height) and (
                ShelfPlacer._width_for_fit(b) < cell.depth
            ):
                eligible.append((b, src))
            else:
                skipped.append((b, src))
        if not eligible:
            ShelfPlacer.LOGGER.info(
                "[vertical_fill_in_cell] no book fits (n=%d)", len(books_with_sources)
            )
            return None

        max_width = max(
            (ShelfPlacer._width_for_place(b) for b, _ in eligible), default=0.0
        )
        depth_offset = ShelfPlacer._depth_offset(cell.depth, max_width)

        eligible = sorted(eligible, key=lambda item: item[0].thickness, reverse=True)
        remaining: list[tuple[Book, str]] = []
        placed: list[tuple[Book, str]] = []
        placements: list[
            tuple[SingleRigidObject, np.ndarray, np.ndarray, bool, float | None]
        ] = []

        gap = ShelfPlacer._GAP
        edge_clearance = ShelfPlacer._GAP
        tail_limit = lower_bound + edge_clearance

        for b, src in eligible:
            t_eff = ShelfPlacer._thickness_for_place(b)
            if offset - t_eff < tail_limit:
                remaining.append((b, src))
                continue

            x_delta = depth_offset
            y_delta = offset - t_eff / 2
            z_delta = b.height / 2 - cell.height / 2 + ShelfPlacer._Z_OFFSET

            pos = (
                axes_rotation.apply([x_delta, side_sign * y_delta, z_delta])
                + axes_origin
            )
            rot = ShelfPlacer._rot_align_to_space(
                b, BookFace.SPINE, BookFace.TOP_EDGE, cell
            )
            ori = rot.as_quat(scalar_first=True)

            placed.append((b, src))
            placements.append((b, pos, ori, False, 15.0))
            offset = offset - t_eff - gap

        if not placed:
            ShelfPlacer.LOGGER.info(
                "[vertical_fill_in_cell] no book fits (n=%d)", len(books_with_sources)
            )
            return None

        if not ShelfPlacer._apply_batch_and_validate(env, placements, space=cell):
            failures: list[int] = []
            for idx, (obj, exp_pos, exp_ori, is_horizontal, tilt_tol) in enumerate(
                placements
            ):
                fin_pos, fin_ori = obj.get_world_pose()
                pos_ok, ori_ok, _, _ = ShelfPlacer._pose_checks(
                    exp_pos, exp_ori, fin_pos, fin_ori, is_horizontal, tilt_tol
                )
                bounds_ok, _, _ = ShelfPlacer._space_obb_check(cell, obj)
                if not (pos_ok and ori_ok and bounds_ok):
                    failures.append(idx)

            last_idx = len(placements) - 1
            if failures == [last_idx]:
                obj, exp_pos, exp_ori, is_horizontal, _ = placements[last_idx]
                fin_pos, fin_ori = obj.get_world_pose()
                pos_ok, ori_ok, _, _ = ShelfPlacer._pose_checks(
                    exp_pos, exp_ori, fin_pos, fin_ori, is_horizontal, 30.0
                )
                bounds_ok, _, _ = ShelfPlacer._space_obb_check(cell, obj)
                if not (pos_ok and ori_ok and bounds_ok):
                    ShelfPlacer.LOGGER.info(
                        "[vertical_fill_in_cell] last book still invalid; dropping"
                    )
                    drop_book, _ = placed.pop()
                    drop_book.prim.set_world_pose([0.0, 0.0, 0.0])
                    if not placed:
                        return None
            else:
                ShelfPlacer.LOGGER.info(
                    "[vertical_fill_in_cell] batch validate failed; placed=%d, remaining=%d",
                    len(placed),
                    len(remaining),
                )
                return None

        # keep any unplaced books out of the way
        for b, _ in remaining + skipped:
            b.prim.set_world_pose([0.0, 0.0, 0.0])

        return ShelfPlacer._build_entry(placed)

    @staticmethod
    def _place_horizontal_in_cell(
        env: StudyRoomEnv,
        cell: ShelfSpace,
        books_with_sources: list[tuple[Book, str]],
        mode: str,  # 'spine_out_stacking' | 'bottom_out_stacking'
    ):
        axes_origin, axes_rotation = cell.get_axes()
        z_cursor = -cell.height / 2 + ShelfPlacer._Z_OFFSET

        placements: list[
            tuple[SingleRigidObject, np.ndarray, np.ndarray, bool, float | None]
        ] = []

        books_with_sources = sorted(
            books_with_sources,
            key=lambda b: b[0].height,
            reverse=True,
        )

        if mode == "spine_out_stacking":
            max_x_extent = max(
                (ShelfPlacer._width_for_place(b) for b, _ in books_with_sources),
                default=0.0,
            )
            outer_face = BookFace.SPINE
            up_face = BookFace.FRONT_COVER
        elif mode == "bottom_out_stacking":
            max_x_extent = max((b.height for b, _ in books_with_sources), default=0.0)
            outer_face = BookFace.BOTTOM_EDGE
            up_face = BookFace.FRONT_COVER
        else:
            ShelfPlacer.LOGGER.info(
                "[horizontal_in_cell] unsupported mode=%s; return None", mode
            )
            return None

        x_local = ShelfPlacer._depth_offset(cell.depth, max_x_extent)

        for b, _ in books_with_sources:
            y_local = 0.0
            t_eff = ShelfPlacer._thickness_for_place(b)
            z_local = z_cursor + t_eff * 0.5

            pos = axes_rotation.apply([x_local, y_local, z_local]) + axes_origin
            rot = ShelfPlacer._rot_align_to_space(b, outer_face, up_face, cell)
            ori = rot.as_quat(scalar_first=True)

            placements.append((b, pos, ori, True, None))

            z_cursor += t_eff + ShelfPlacer._GAP

        if not ShelfPlacer._apply_batch_and_validate(env, placements, space=cell):
            ShelfPlacer.LOGGER.info(
                "[horizontal_in_cell] batch placement failed; return None (books=%d, mode=%s)",
                len(books_with_sources),
                mode,
            )
            return None

        return ShelfPlacer._build_entry(books_with_sources)

    @staticmethod
    def place_in_cell(
        env: StudyRoomEnv,
        cell: ShelfSpace,
        books_with_sources: list[tuple[Book, str]],
        option=None,  # None | 'vertical_side' | 'vertical_fill' | 'spine_out_stacking' | 'bottom_out_stacking'
    ):
        """Place books into one shelf cell.

        Args:
            env: Simulation environment.
            cell: Target shelf cell.
            books_with_sources: Books and their source asset paths.
            option: Optional placement mode override.

        Returns:
            Placement metadata dictionary on success, an empty dict for no books, or None on failure.
        """
        if not books_with_sources:
            return {}

        books = [b for b, _ in books_with_sources]
        feasible = ShelfPlacer.enumerate_feasible_poses(cell, books)
        if not feasible:
            ShelfPlacer.LOGGER.info(
                "[place_in_cell] no feasible options, return None (n_books=%d)",
                len(books),
            )
            return None

        if option is None:
            choice = ShelfPlacer._weighted_choice(
                feasible, ShelfPlacer._CELL_MODE_WEIGHTS
            )
            ShelfPlacer.LOGGER.info(
                "[place_in_cell] option=None -> weighted choice=%s among %s",
                choice,
                feasible,
            )
        else:
            if option not in feasible:
                ShelfPlacer.LOGGER.info(
                    "[place_in_cell] given option=%s not feasible; feasible=%s; return None",
                    option,
                    feasible,
                )
                return None
            choice = option
            ShelfPlacer.LOGGER.info("[place_in_cell] use given option=%s", choice)

        if choice == "vertical_side":
            placed = ShelfPlacer._place_vertical_in_cell(env, cell, books_with_sources)
        elif choice == "vertical_fill":
            placed = ShelfPlacer._place_vertical_fill_in_cell(
                env, cell, books_with_sources
            )
        else:
            placed = ShelfPlacer._place_horizontal_in_cell(
                env, cell, books_with_sources, mode=choice
            )

        if placed is None:
            ShelfPlacer.LOGGER.info(
                "[place_in_cell] placement returns None; reset objects and step() (n=%d)",
                len(books_with_sources),
            )
            for b, _ in books_with_sources:
                b.prim.set_world_pose([0.0, 0.0, 0.0])
            env.step()
            return None

        return placed

    @staticmethod
    def _panel_pile_span(mode: str, pile: list[tuple[Book, str]]) -> float:
        if mode == "vertical_side":
            total_t = sum(ShelfPlacer._thickness_for_place(b) for b, _ in pile)
            return total_t + ShelfPlacer._GAP * (len(pile) + 1)
        elif mode in ("spine_out_stacking", "bottom_out_stacking"):
            if not pile:
                return 0.0
            if mode == "spine_out_stacking":
                y_extent = max(b.height for b, _ in pile)
            else:
                y_extent = max(ShelfPlacer._width_for_place(b) for b, _ in pile)
            return y_extent + 2.0 * ShelfPlacer._GAP
        else:
            ShelfPlacer.LOGGER.info(
                "[panel_pile_span] unsupported mode=%s; span=0", mode
            )
            return 0.0

    @staticmethod
    def _panel_deco_span(obj: RigidDecoration, is_bookend: bool) -> float:
        """
        Conservative lateral span for a panel decoration.

        Yaw jitter (±90°) can project both local X/Y onto panel width; bound with XY
        diagonal so books and decos do not overlap.
        """
        # bookend rotates 90° before yaw jitter; swap footprint accordingly
        width = min(obj.size_x, obj.size_y) if is_bookend else obj.size_y
        depth = obj.size_y if is_bookend else obj.size_x
        return math.hypot(width, depth) + 2.0 * ShelfPlacer._GAP

    @staticmethod
    def _panel_place_pile(
        env: StudyRoomEnv,
        panel: ShelfSpace,
        pile: list[tuple[Book, str]],
        mode: str,
        start_lateral: float,
    ):
        axes_origin, axes_rotation = panel.get_axes()

        if mode == "vertical_side":
            cur = start_lateral + ShelfPlacer._GAP
            max_width = max(
                (ShelfPlacer._width_for_place(b) for b, _ in pile), default=0.0
            )
            depth_offset = ShelfPlacer._depth_offset(panel.depth, max_width)
            placements: list[
                tuple[SingleRigidObject, np.ndarray, np.ndarray, bool, float | None]
            ] = []
            for b, _ in pile:
                x_delta = depth_offset
                t_eff = ShelfPlacer._thickness_for_place(b)
                lateral = cur + t_eff * 0.5
                local = np.array([x_delta, lateral, 0.0], dtype=float)
                pos = axes_origin + axes_rotation.apply(local)
                pos[2] = (
                    axes_origin[2]
                    - panel.height * 0.5
                    + b.height * 0.5
                    + ShelfPlacer._Z_OFFSET
                )
                rot = ShelfPlacer._rot_align_to_space(
                    b, BookFace.SPINE, BookFace.TOP_EDGE, panel
                )
                ori = rot.as_quat(scalar_first=True)

                placements.append((b, pos, ori, False, None))

                cur += t_eff + ShelfPlacer._GAP

            if not ShelfPlacer._apply_batch_and_validate(env, placements, space=panel):
                ShelfPlacer.LOGGER.info(
                    "[panel_place_pile] vertical batch validate failed; start=%.3f",
                    start_lateral,
                )
                return None

            return ShelfPlacer._build_entry(pile)

        elif mode in ("spine_out_stacking", "bottom_out_stacking"):
            if mode == "spine_out_stacking":
                y_extent = max((b.height for b, _ in pile), default=0.0)
                x_extent = max(
                    (ShelfPlacer._width_for_place(b) for b, _ in pile), default=0.0
                )
                outer_face = BookFace.SPINE
                up_face = BookFace.FRONT_COVER
            else:
                y_extent = max(
                    (ShelfPlacer._width_for_place(b) for b, _ in pile), default=0.0
                )
                x_extent = max((b.height for b, _ in pile), default=0.0)
                outer_face = BookFace.BOTTOM_EDGE
                up_face = BookFace.FRONT_COVER

            x_local = ShelfPlacer._depth_offset(panel.depth, x_extent)

            lateral_center = start_lateral + ShelfPlacer._GAP + y_extent * 0.5
            z_cursor = -panel.height * 0.5 + ShelfPlacer._Z_OFFSET

            pile = sorted(pile, key=lambda x: x[0].height, reverse=True)
            placements: list[
                tuple[SingleRigidObject, np.ndarray, np.ndarray, bool, float | None]
            ] = []
            for b, _ in pile:
                y_local = lateral_center
                t_eff = ShelfPlacer._thickness_for_place(b)
                z_local = z_cursor + t_eff * 0.5

                pos = axes_rotation.apply([x_local, y_local, z_local]) + axes_origin
                rot = ShelfPlacer._rot_align_to_space(b, outer_face, up_face, panel)
                ori = rot.as_quat(scalar_first=True)

                placements.append((b, pos, ori, True, None))

                z_cursor += t_eff + ShelfPlacer._GAP

            if not ShelfPlacer._apply_batch_and_validate(env, placements, space=panel):
                ShelfPlacer.LOGGER.info(
                    "[panel_place_pile] stack batch validate failed; mode=%s, y_center=%.3f",
                    mode,
                    lateral_center,
                )
                return None

            return ShelfPlacer._build_entry(pile)

        else:
            ShelfPlacer.LOGGER.info(
                "[panel_place_pile] unsupported mode=%s; return None", mode
            )
            return None

    @staticmethod
    def _panel_place_deco(
        env: StudyRoomEnv,
        panel: ShelfSpace,
        deco_with_source: tuple[RigidDecoration, str],
        start_lateral: float,
        is_bookend: bool,
    ):
        axes_origin, axes_rotation = panel.get_axes()
        obj, src = deco_with_source

        if is_bookend and obj.size_x < obj.size_y:
            width = obj.size_x
        else:
            width = obj.size_y

        deco_radius = math.hypot(obj.size_x, obj.size_y) * 0.5
        front_gap = random.uniform(
            ShelfPlacer._PANEL_FRONT_GAP_MIN, ShelfPlacer._PANEL_FRONT_GAP_MAX
        )
        x_local = panel.depth * 0.5 - deco_radius - front_gap

        lateral_center = start_lateral + ShelfPlacer._GAP + width * 0.5
        local = np.array([x_local, lateral_center, 0.0], dtype=float)
        pos = axes_origin + axes_rotation.apply(local)
        pos[2] = axes_origin[2] - panel.height * 0.5 + ShelfPlacer._Z_OFFSET

        forward1 = panel.facing
        up1 = np.array([0.0, 0.0, 1.0], dtype=float)
        rot = axes_to_rotation(forward1, up1)

        # adjust for bookend aspect
        if is_bookend and obj.size_x < obj.size_y:
            rot = R.from_euler("Z", 90.0, degrees=True) * rot

        # panel deco uses randomized yaw; cell stays unrotated
        yaw = random.uniform(-ShelfPlacer._PANEL_DECO_YAW, ShelfPlacer._PANEL_DECO_YAW)
        rot = R.from_euler("Z", yaw, degrees=True) * rot

        ori = rot.as_quat(scalar_first=True)

        env.add_or_set_object(obj, pos, ori)
        fpos, fori = obj.get_world_pose()

        ShelfPlacer.LOGGER.info(
            "[deco] start=%.3f center=%.3f panel.w=%.3f margin=%.3f z=%.3f",
            start_lateral,
            lateral_center,
            panel.width,
            ShelfPlacer._MARGIN,
            pos[2],
        )

        return {
            "directory": src,
            "position": fpos.tolist(),
            "orientation": fori.tolist(),
        }

    @staticmethod
    def place_on_panel(
        env: StudyRoomEnv,
        panel: ShelfSpace,
        books_with_sources: list[tuple[Book, str]],
        decorations: list[tuple["SingleRigidObject", str]]
        | tuple["SingleRigidObject", str]
        | None = None,
        *,
        pile_count: int = 1,
        mode_override: str | None = None,
        is_bookend: bool = False,
        book_piles: list[list[tuple[Book, str]]] | None = None,
    ):
        """Place books and decorations on a shelf panel.

        Args:
            env: Simulation environment.
            panel: Target shelf panel.
            books_with_sources: Books and their source asset paths.
            decorations: Optional decorations and their source paths.
            pile_count: Number of book piles to create.
            mode_override: Optional placement mode override for each pile.
            is_bookend: Whether decorations should be treated as bookends.
            book_piles: Optional precomputed piles of books.

        Returns:
            Pair of book metadata and decoration metadata on success, or None on failure.
        """
        if book_piles is not None:
            book_piles = [p for p in book_piles if p]
            if not book_piles and not decorations:
                return None
            pile_count = len(book_piles)
            n_books = sum(len(p) for p in book_piles)
        else:
            n_books = len(books_with_sources)
            if pile_count <= 0 and not decorations:
                return None
            if pile_count > n_books:
                return None

        if decorations is None:
            deco_list: list[tuple["SingleRigidObject", str]] = []
        elif isinstance(decorations, tuple):
            deco_list = [decorations]
        else:
            deco_list = list(decorations)

        # --- split books evenly into `pile_count` piles
        def _split_even(seq, k):
            if k <= 0:
                return []
            if k == 1:
                return [seq] if seq else []
            n = len(seq)
            base, extra = divmod(n, k)
            piles, idx = [], 0
            for i in range(k):
                take = base + (1 if i < extra else 0)
                piles.append(seq[idx : idx + take])
                idx += take
            return [p for p in piles if p]

        if book_piles is None:
            book_piles = _split_even(books_with_sources, pile_count)

        # --- assign a feasible mode to each book pile
        piles_with_modes = []
        for pile in book_piles:
            books_only = [b for b, _ in pile]
            modes = ShelfPlacer.enumerate_feasible_poses(
                panel, books_only, include_vertical_fill=False
            )
            modes = ShelfPlacer.filter_feasible_modes_by_space(panel, modes)
            if not modes:
                return None
            if mode_override is not None:
                if mode_override not in modes:
                    return None
                mode = mode_override
            else:
                mode = ShelfPlacer._weighted_choice(
                    modes, ShelfPlacer._PANEL_MODE_WEIGHTS
                )
            piles_with_modes.append(("books", mode, pile))

        # --- add decoration as an extra pile
        if deco_list:
            for deco in deco_list:
                piles_with_modes.append(("deco", "deco", [deco]))

        if not piles_with_modes:
            return None

        # --- compute spans for each pile
        margin = ShelfPlacer._MARGIN
        usable_w = max(panel.width - 2.0 * margin, 0.0)
        half_w = panel.width * 0.5
        left_edge = -half_w + margin

        spans = []
        for kind, mode, payload in piles_with_modes:
            if kind == "books":
                span = ShelfPlacer._panel_pile_span(mode, payload)
            else:
                obj, _ = payload[0]
                span = ShelfPlacer._panel_deco_span(obj, is_bookend)
            if span <= 0 or not np.isfinite(span):
                return None
            spans.append(span)

        total_span = sum(spans)
        extra_gap = 0.0
        if len(spans) > 1:
            extra_gap = ShelfPlacer._PANEL_PILE_EXTRA_GAP * (len(spans) - 1)
        if total_span + extra_gap > usable_w:
            return None

        # --- distribute free space into gaps
        free_len = usable_w - total_span - extra_gap
        if len(spans) == 1:
            gaps = [free_len * 0.5, free_len * 0.5]
        else:
            alphas = np.ones(len(spans) + 1, dtype=float)
            gaps = (
                np.random.dirichlet(alphas) * free_len
                if free_len > 0
                else np.zeros(len(spans) + 1, dtype=float)
            )
            # add fixed extra gap between piles (not at ends)
            gaps[1:-1] = gaps[1:-1] + ShelfPlacer._PANEL_PILE_EXTRA_GAP

        # --- compute start positions
        starts = []
        cursor = left_edge + gaps[0]
        for i, sp in enumerate(spans):
            starts.append(cursor)
            cursor += sp + gaps[i + 1]

        # --- place piles sequentially
        books_meta = {}
        deco_meta = {}
        deco_counter = 0
        pending_decos: list[tuple[tuple["SingleRigidObject", str], float]] = []
        for (kind, mode, payload), start in zip(piles_with_modes, starts):
            start_rel = float(start)

            if kind == "books":
                placed = ShelfPlacer._panel_place_pile(
                    env, panel, payload, mode, start_rel
                )
                if placed is None:
                    return None
                books_meta.update(placed)
            else:
                pending_decos.append((payload[0], start_rel))

        # Place decorations after all book piles succeed to avoid repeated add/remove
        for deco_payload, start_rel in pending_decos:
            deco_counter += 1
            deco_entry = ShelfPlacer._panel_place_deco(
                env, panel, deco_payload, start_rel, is_bookend
            )
            if deco_entry is None:
                return None
            key = (
                "on_shelf_deco"
                if deco_counter == 1
                else f"on_shelf_deco_{deco_counter}"
            )
            deco_meta[key] = deco_entry

        return books_meta, deco_meta
