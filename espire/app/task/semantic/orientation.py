"""Orientation filtering helpers for shelf and relative-reference semantics."""

import math
import re

import numpy as np

from espire.app.task.semantic.shared import (
    EPS_AXIS,
    _filter_same_panel_pairs,
    collect_rel_candidates_with_ref,
    filter_shelf_near_row_candidates,
    is_near_token,
    is_shelf_near_token,
    log_invalid_arg,
    slot_translation_from_cell,
)
from espire.app.task.semantic.resolver import with_translation_in
from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv

_ORI_DIRECTION_BASE = (
    "ori_y+",
    "ori_y-",
    "ori_x+",
    "ori_x-",
    "ori_z+",
    "ori_z-",
    "ori_y+i",
    "ori_y-i",
    "ori_z+i",
    "ori_z-i",
)

_ORI_DIRECTION_RULES = {
    "ori_y+": (1, True),
    "ori_y-": (1, False),
    "ori_x+": (0, True),
    "ori_x-": (0, False),
    "ori_z+": (2, True),
    "ori_z-": (2, False),
    "ori_y+i": (1, True),
    "ori_y-i": (1, False),
    "ori_z+i": (2, True),
    "ori_z-i": (2, False),
}

_OCLOCK_PATTERN = re.compile(r"^\s*<\s*oclock\s*>\s*=\s*(\d{1,2})\s*$")
_ORI_DOM_ANGLE_DEG = 30.0  # allow +/- 30 deg around axis (60 deg sector)
_ORI_DOM_COS = math.cos(math.radians(_ORI_DOM_ANGLE_DEG))


def pairs_for_immediate_slot(
    candidates: list,
    ref_axes: tuple[np.ndarray, np.ndarray],
    ref_space: ShelfSpace,
) -> list[tuple[ShelfSpace, np.ndarray]]:
    """Pair shelf-cell candidates with slot-relative translations.

    Args:
        candidates: Candidate objects to examine.
        ref_axes: Reference origin and rotation matrix.
        ref_space: Reference shelf cell.

    Returns:
        Shelf-cell candidates paired with slot-relative translations.
    """
    pairs = []
    for c in candidates:
        if not isinstance(c, ShelfSpace) or c.cell_type != "cell":
            continue
        local_t = slot_translation_from_cell(c, ref_space, ref_axes)
        pairs.append((c, local_t))
    return pairs


def pairs_for_translation(
    candidates: list,
    ref_axes: tuple[np.ndarray, np.ndarray],
    panel_ref: ShelfSpace | None,
) -> list[tuple[object, np.ndarray]]:
    """Pair candidates with translations in a reference frame.

    Args:
        candidates: Candidate objects to transform.
        ref_axes: Reference origin and rotation matrix.
        panel_ref: Optional panel used to restrict same-panel matches.

    Returns:
        Candidate objects paired with reference-frame translations.
    """
    pairs = with_translation_in(candidates, ref_axes)
    return _filter_same_panel_pairs(pairs, panel_ref)


def passes_direction_sign(value: float, positive: bool, *, span: float = 0.0) -> bool:
    """Check whether a signed coordinate satisfies a direction constraint.

    Args:
        value: Signed coordinate value along the tested axis.
        positive: Whether the target direction is positive.
        span: Optional span margin to discount near-zero offsets.

    Returns:
        ``True`` when the coordinate satisfies the direction constraint.
    """
    if positive:
        return value - span > EPS_AXIS
    return value + span < -EPS_AXIS


def passes_immediate_slot_constraints(
    obj: ShelfSpace,
    axis: int,
    ref_space: ShelfSpace,
) -> bool:
    """Check adjacency constraints for immediate slot relations.

    Args:
        obj: Candidate shelf cell.
        axis: Dominant relation axis.
        ref_space: Reference shelf cell.

    Returns:
        ``True`` when the candidate satisfies immediate-slot adjacency rules.
    """
    if axis == 2 and (
        obj.col_idx[1] < ref_space.col_idx[0]
        or ref_space.col_idx[1] < obj.col_idx[0]
    ):
        return False
    if axis == 2 and abs(obj.row_idx[0] - ref_space.row_idx[0]) != 1:
        return False
    if axis == 1 and (
        obj.row_idx[1] < ref_space.row_idx[0]
        or ref_space.row_idx[1] < obj.row_idx[0]
    ):
        return False
    if axis == 1 and abs(obj.col_idx[0] - ref_space.col_idx[0]) != 1:
        return False
    return True


def passes_generation_dominance(loc: np.ndarray, axis: int) -> bool:
    """Check that one axis dominates a generated offset.

    Args:
        loc: Candidate offset in the reference frame.
        axis: Axis that should dominate the offset.

    Returns:
        ``True`` when the requested axis dominates the offset magnitude.
    """
    abs_loc = np.abs(loc)
    if axis in (0, 1):
        planar_strength = float(math.hypot(abs_loc[0], abs_loc[1]))
        if planar_strength <= EPS_AXIS:
            return False
        axis_strength = float(abs_loc[axis])
        ref_strength = planar_strength
    else:
        axis_strength = float(abs_loc[2])
        ref_strength = float(np.linalg.norm(abs_loc))
        if ref_strength <= EPS_AXIS:
            return False
    return axis_strength >= _ORI_DOM_COS * ref_strength


def ori_axis_filter(
    a: str,
    b: str,
    direction: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
    is_generation: bool = False,
):
    """Filter candidates by continuous orientation-axis relations.

    Args:
        a: Subject token.
        b: Reference token.
        direction: Orientation-direction token.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.
        is_generation: Whether generation-time dominance checks are enabled.

    Returns:
        Candidates satisfying the requested orientation-axis relation.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    if direction not in _ORI_DIRECTION_RULES:
        log_invalid_arg(
            "rel_with_orientation_filter",
            "direction",
            direction,
            list(_ORI_DIRECTION_RULES.keys()),
        )
        return []

    resolved = collect_rel_candidates_with_ref(
        a,
        b,
        scope_1,
        scope_2,
        env=env,
        caller="rel_with_orientation_filter",
    )
    if resolved is None:
        return []
    candidates, ref_axes, ref_space = resolved

    axis, positive = _ORI_DIRECTION_RULES[direction]
    is_shelf_near = is_shelf_near_token(b)
    is_near = is_near_token(b)
    is_immediate = direction.endswith("i")

    if is_shelf_near and ref_space is not None:
        candidates = filter_shelf_near_row_candidates(
            candidates, ref_space, axis=axis
        )

    immediate_slot = (
        is_immediate
        and is_shelf_near
        and ref_space is not None
        and ref_space.cell_type == "cell"
        and axis in (1, 2)
    )
    if is_shelf_near and ref_space is not None and ref_space.cell_type == "cell":
        if axis == 0:
            return []

    if immediate_slot:
        if ref_space is None:
            return []
        pairs = pairs_for_immediate_slot(candidates, ref_axes, ref_space)
    else:
        pairs = pairs_for_translation(candidates, ref_axes, ref_space)

    if not pairs:
        return []

    result = []
    for obj, loc in pairs:
        value = loc[axis]
        span = 0.0
        if immediate_slot:
            if not passes_immediate_slot_constraints(obj, axis, ref_space):
                continue
        if not passes_direction_sign(value, positive, span=span):
            continue
        if is_generation and is_near:
            if not passes_generation_dominance(loc, axis):
                continue
        result.append(obj)
    return result


def ori_oclock_filter(
    a: str,
    b: str,
    cond: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Filter candidates by o'clock direction in the XY plane.

    Args:
        a: Subject token.
        b: Reference token.
        cond: O'clock condition token.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.

    Returns:
        Candidates whose XY direction matches the requested o'clock sector.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    resolved = collect_rel_candidates_with_ref(
        a,
        b,
        scope_1,
        scope_2,
        env=env,
        caller="rel_with_orientation_range",
    )
    if resolved is None:
        return []
    candidates, ref_axes, ref_space = resolved

    is_shelf_near = is_shelf_near_token(b)
    if is_shelf_near and ref_space is not None:
        candidates = filter_shelf_near_row_candidates(
            candidates, ref_space, axis=1
        )

    pairs = with_translation_in(candidates, ref_axes)
    panel_ref = ref_space if is_shelf_near and ref_space is not None else None
    pairs = _filter_same_panel_pairs(pairs, panel_ref)
    if not pairs:
        return []

    if m := _OCLOCK_PATTERN.match(cond):
        clock_num = int(m.group(1))
        center_angle = (clock_num % 12) * 30.0
    else:
        log_invalid_arg(
            "rel_with_orientation_range",
            "cond",
            cond,
            ["oclock=<1-12>", "<oclock>=<1-12>"],
        )
        return []

    within = 15.0
    lo = (center_angle - within) % 360
    hi = (center_angle + within) % 360

    def in_range(a_deg: float) -> bool:
        if lo < hi:
            return lo <= a_deg <= hi
        else:
            return a_deg >= lo or a_deg <= hi

    result = []
    for o, t in pairs:
        x, y = t[0], t[1]
        if abs(x) < 1e-4 and abs(y) < 1e-4:
            continue
        ang = math.degrees(math.atan2(-y, x))
        if ang < 0:
            ang += 360
        if in_range(ang):
            result.append(o)

    return result
