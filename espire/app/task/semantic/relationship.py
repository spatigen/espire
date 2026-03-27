"""Semantic relation helpers for directional and ranking queries."""

import re

import numpy as np

from espire.app.task.semantic.shared import (
    EPS_AXIS,
    EPS_ORI_RANK,
    collect_rel_candidates,
    collect_rel_candidates_with_ref,
    _filter_same_panel_pairs,
    log_invalid_arg,
    resolve_between_refs,
)
from espire.app.task.semantic.resolver import with_translation_in
from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.geometry.spatial_transform import OrientedBBox
from espire.utils.logger import get_logger

LOGGER = get_logger(__name__)

_REL_DIRECTION_BASE = (
    "rel_y+",
    "rel_y-",
    "rel_x+",
    "rel_x-",
    "rel_z+",
    "rel_z-",
)
_REL_DIRECTION_SORT = (
    "most_y+",
    "most_y-",
    "most_z+",
    "most_z-",
    "rank_most_y+",
    "rank_most_y-",
    "rank_shelf_y+",
    "rank_shelf_y-",
    "rank_shelf_y",
    "rank_shelf_z+",
    "rank_shelf_z-",
    "rank_shelf_z",
)
_REL_SHELF_SORT = (
    "shelf_y+",
    "shelf_y-",
    "shelf_z+",
    "shelf_z-",
    "shelf_ym",
    "shelf_zm",
)

_REL_DIRECTION_RULES = {
    "rel_y+": (1, True),
    "rel_y-": (1, False),
    "rel_x+": (0, True),
    "rel_x-": (0, False),
    "rel_z+": (2, True),
    "rel_z-": (2, False),
}

_SORT_RULES_MOST: dict[str, tuple[int, bool, int]] = {
    "most_y+": (1, True, 0),
    "rank_most_y+": (1, True, 1),
    "most_y": (1, True, 0),
    "rank_most_y": (1, True, 1),
    "most_y-": (1, False, 0),
    "rank_most_y-": (1, False, 1),
    "most_z+": (2, True, 0),
    "most_z": (2, True, 0),
    "most_z-": (2, False, 0),
}
_SHELF_SIGN_RULES: dict[str, tuple[int, str]] = {
    "shelf_y+": (1, "+"),
    "shelf_y-": (1, "-"),
    "shelf_z+": (2, "+"),
    "shelf_z-": (2, "-"),
}
_SHELF_MIDDLE_RULES: dict[str, int] = {
    "shelf_ym": 1,
    "shelf_zm": 2,
}
_SHELF_RANK_RULES: dict[str, tuple[int, str]] = {
    "rank_shelf_y+": (1, "+"),
    "rank_shelf_y": (1, "+"),
    "rank_shelf_y-": (1, "-"),
    "rank_shelf_z+": (2, "+"),
    "rank_shelf_z": (2, "+"),
    "rank_shelf_z-": (2, "-"),
}

_RANK_ORI_PATTERN = re.compile(
    r"^\s*<\s*(rank_most_y\+|rank_most_y-|rank_shelf_y\+|rank_shelf_y-|rank_shelf_z\+|rank_shelf_z-|rank_shelf_y|rank_shelf_z)\s*>\s*=\s*(\d+)\s*$"
)


def _sample_space_for_col(env: StudyRoomEnv, col: int) -> ShelfSpace | None:
    cells = env.shelf.get_cells_in_col(col)
    return cells[0] if cells else None


def _sample_space_for_row(env: StudyRoomEnv, row: int) -> ShelfSpace | None:
    cells = env.shelf.get_cells_in_row(row)
    return cells[0] if cells else None


def _axis_positive_is_max_index(
    env: StudyRoomEnv, ref_axes: tuple[np.ndarray, np.ndarray], axis: int
) -> bool:
    if axis == 1:
        min_idx, max_idx = 0, env.shelf.num_cols - 1
        min_space = _sample_space_for_col(env, min_idx)
        max_space = _sample_space_for_col(env, max_idx)
    else:
        min_idx, max_idx = 0, env.shelf.num_rows - 1
        min_space = _sample_space_for_row(env, min_idx)
        max_space = _sample_space_for_row(env, max_idx)
    if min_space is None or max_space is None:
        return True
    pairs = with_translation_in([min_space, max_space], ref_axes)
    LOGGER.debug("Shelf axis anchor pairs: %s", pairs)
    values = {obj: loc[axis] for obj, loc in pairs}
    min_val = values.get(min_space, 0.0)
    max_val = values.get(max_space, 0.0)
    if max_val == min_val:
        return True
    return max_val > min_val


def _target_shelf_index(
    env: StudyRoomEnv,
    ref_axes: tuple[np.ndarray, np.ndarray],
    *,
    axis: int,
    sign: str,
    rank: int,
) -> int | None:
    if axis == 1:
        count = env.shelf.num_cols
    else:
        count = env.shelf.num_rows
    if rank <= 0 or count <= 0 or rank > count:
        return None
    positive_is_max = _axis_positive_is_max_index(env, ref_axes, axis)
    from_max = positive_is_max if sign == "+" else not positive_is_max
    max_idx = count - 1
    LOGGER.debug(
        "Shelf index computation count=%s positive_is_max=%s from_max=%s rank=%s",
        count,
        positive_is_max,
        from_max,
        rank,
    )
    LOGGER.debug(
        "Shelf index computed=%s",
        max_idx - (rank - 1) if from_max else 0 + (rank - 1),
    )
    if from_max:
        return max_idx - (rank - 1)
    return 0 + (rank - 1)


def _filter_shelf_index_candidates(
    candidates: list,
    *,
    axis: int,
    target_idx: int,
) -> list[ShelfSpace]:
    result: list[ShelfSpace] = []
    for obj in candidates:
        LOGGER.debug(
            "Shelf candidate obj=%s col_idx=%s row_idx=%s",
            obj,
            getattr(obj, "col_idx", None),
            getattr(obj, "row_idx", None),
        )
        if not isinstance(obj, ShelfSpace):
            continue
        if axis == 1:
            if obj.col_idx[0] <= target_idx <= obj.col_idx[1]:
                result.append(obj)
        else:
            if obj.row_idx[0] <= target_idx <= obj.row_idx[1]:
                result.append(obj)
    return result


def _middle_shelf_indices(env: StudyRoomEnv, *, axis: int) -> set[int]:
    count = env.shelf.num_cols if axis == 1 else env.shelf.num_rows
    if count <= 2:
        return set()
    return set(range(1, count - 1))


def select_orientation_sort_group(
    pairs: list[tuple[UsdObject | ShelfSpace, np.ndarray]],
    *,
    axis: int,
    reverse: bool,
    k: int,
    use_row_col: bool,
) -> list[UsdObject | ShelfSpace]:
    """Return the kth orientation-sorted group under the requested tolerance."""
    if not pairs:
        return []

    pairs.sort(key=lambda x: x[1][axis], reverse=reverse)
    eps = EPS_AXIS if use_row_col else EPS_ORI_RANK
    if use_row_col:
        groups: list[list[tuple[UsdObject | ShelfSpace, np.ndarray]]] = []
        group_vals: list[float] = []
        for obj, trans in pairs:
            val = float(trans[axis])
            if not groups:
                groups.append([(obj, trans)])
                group_vals.append(val)
                continue
            if abs(val - group_vals[-1]) <= eps:
                groups[-1].append((obj, trans))
            else:
                groups.append([(obj, trans)])
                group_vals.append(val)
        if k >= len(groups):
            return []
        return [obj for obj, _ in groups[k]]

    if k >= len(pairs):
        return []
    target_val = pairs[k][1][axis]
    return [obj for obj, trans in pairs if abs(trans[axis] - target_val) <= eps]


def rel_between(
    a: str,
    b: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Filter candidates whose centers lie between reference objects.

    Args:
        a: Subject token to resolve.
        b: Reference token to resolve.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.

    Returns:
        Candidates whose centers lie within the reference bounds.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    refs = resolve_between_refs(env, b, scope_2)
    if len(refs) < 2:
        log_invalid_arg("rel_with_between", "ref", b, [">=2 references"])
        return []

    candidates = collect_rel_candidates(
        a, b, "rel_with_between", env, scope_1, refs
    )
    if not candidates:
        return []

    def _axis_bounds(obb: OrientedBBox, axis: np.ndarray) -> tuple[float, float]:
        center = np.asarray(obb.center, dtype=float)
        half_extents = np.asarray(obb.half_extent, dtype=float)
        axes_w = obb.axes.apply(np.eye(3))
        proj_coeffs = axes_w @ axis
        radius = float(np.sum(np.abs(proj_coeffs) * half_extents))
        c = float(np.dot(center, axis))
        return c - radius, c + radius

    x_axis = np.array([1.0, 0.0, 0.0], dtype=float)
    y_axis = np.array([0.0, 1.0, 0.0], dtype=float)

    x_los: list[float] = []
    x_his: list[float] = []
    y_los: list[float] = []
    y_his: list[float] = []
    for r in refs:
        obb = r.get_obb()
        x_lo_i, x_hi_i = _axis_bounds(obb, x_axis)
        y_lo_i, y_hi_i = _axis_bounds(obb, y_axis)
        x_los.append(x_lo_i)
        x_his.append(x_hi_i)
        y_los.append(y_lo_i)
        y_his.append(y_hi_i)

    x_lo, x_hi = min(x_los), max(x_his)
    y_lo, y_hi = min(y_los), max(y_his)
    eps = 1e-4
    if x_lo > x_hi or y_lo > y_hi:
        return []

    result = []
    for c in candidates:
        pos = c.get_world_pose()[0]
        if (x_lo - eps) <= pos[0] <= (x_hi + eps) and (y_lo - eps) <= pos[1] <= (y_hi + eps):
            result.append(c)
    return result


def rel_dir_filter(
    a: str,
    b: str,
    direction: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Filter candidates by a directional relation token.

    Args:
        a: Subject token to resolve.
        b: Reference token to resolve.
        direction: Direction token such as ``rel_x+``.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.

    Returns:
        Candidates that satisfy the directional relation.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    if direction not in _REL_DIRECTION_RULES:
        log_invalid_arg(
            "rel_with_orientation_filter",
            "direction",
            direction,
            list(_REL_DIRECTION_RULES.keys()),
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

    axis, positive = _REL_DIRECTION_RULES[direction]
    pairs = with_translation_in(candidates, ref_axes)
    pairs = _filter_same_panel_pairs(pairs, ref_space)
    if not pairs:
        return []

    result = []
    for obj, loc in pairs:
        value = loc[axis]
        if positive:
            if value <= EPS_AXIS:
                continue
        else:
            if value >= -EPS_AXIS:
                continue
        result.append(obj)
    return result


def rel_axis_rank_most(
    a: str,
    b: str,
    mode: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Select candidates by most/rank-most orientation rules.

    Args:
        a: Subject token to resolve.
        b: Reference token to resolve.
        mode: Ranking mode token.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.

    Returns:
        Candidates selected by the requested orientation ranking.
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
        caller="rel_with_orientation_select",
    )
    if resolved is None:
        return []
    candidates, ref_axes, ref_space = resolved

    if m := _RANK_ORI_PATTERN.match(mode):
        token = m.group(1)
        if not token.startswith("rank_most_"):
            log_invalid_arg("rel_with_orientation_select", "token", token)
            return []
        rank_idx = int(m.group(2)) - 1
        if rank_idx < 0:
            log_invalid_arg("rel_with_orientation_select", "rank", mode)
            return []
        axis_dir = {
            "rank_most_y+": (1, True),
            "rank_most_y-": (1, False),
        }.get(token)
        if axis_dir is None:
            log_invalid_arg("rel_with_orientation_select", "token", token)
            return []
        axis, reverse = axis_dir
        k = rank_idx
    else:
        if mode not in _SORT_RULES_MOST:
            log_invalid_arg(
                "rel_with_orientation_select",
                "mode",
                mode,
                list(_SORT_RULES_MOST.keys()),
            )
            return []
        axis, reverse, k = _SORT_RULES_MOST[mode]

    pairs = with_translation_in(candidates, ref_axes)
    if not pairs:
        return []
    return select_orientation_sort_group(
        pairs, axis=axis, reverse=reverse, k=k, use_row_col=False
    )


def rel_axis_rank_shelf(
    a: str,
    b: str,
    mode: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Select candidates by shelf-row or shelf-column ranking rules.

    Args:
        a: Subject token to resolve.
        b: Reference token to resolve.
        mode: Shelf ranking mode token.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.

    Returns:
        Candidates selected by the requested shelf ranking.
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
        caller="rel_with_orientation_select",
    )
    if resolved is None:
        return []
    candidates, ref_axes, ref_space = resolved

    if mode in _SHELF_MIDDLE_RULES:
        axis = _SHELF_MIDDLE_RULES[mode]
        middle = _middle_shelf_indices(env, axis=axis)
        if not middle:
            return []
        def in_middle(space: ShelfSpace) -> bool:
            if axis == 1:
                return any(
                    idx in middle
                    for idx in range(space.col_idx[0], space.col_idx[1] + 1)
                )
            return any(
                idx in middle
                for idx in range(space.row_idx[0], space.row_idx[1] + 1)
            )
        candidates = [
            c
            for c in candidates
            if isinstance(c, ShelfSpace) and in_middle(c)
        ]
        if not candidates:
            return []
        return candidates

    if m := _RANK_ORI_PATTERN.match(mode):
        token = m.group(1)
        if not token.startswith("rank_shelf_"):
            log_invalid_arg("rel_with_orientation_select", "token", token)
            return []
        rank_idx = int(m.group(2)) - 1
        if rank_idx < 0:
            log_invalid_arg("rel_with_orientation_select", "rank", mode)
            return []
        axis_sign = _SHELF_RANK_RULES.get(token)
        if axis_sign is None:
            log_invalid_arg("rel_with_orientation_select", "token", token)
            return []
        axis, sign = axis_sign
        k = rank_idx
    else:
        axis_sign = _SHELF_SIGN_RULES.get(mode)
        if axis_sign is None:
            log_invalid_arg(
                "rel_with_orientation_select",
                "mode",
                mode,
                list(_SHELF_SIGN_RULES.keys()),
            )
            return []
        axis, sign = axis_sign
        k = 0
    LOGGER.debug("Shelf rank mode axis=%s sign=%s rank=%s", axis, sign, k)
    target_idx = _target_shelf_index(env, ref_axes, axis=axis, sign=sign, rank=k + 1)
    if target_idx is None:
        return []
    candidates = _filter_shelf_index_candidates(
        candidates, axis=axis, target_idx=target_idx
    )
    if not candidates:
        return []
    return candidates
