"""Semantic distance filters and ranking helpers."""

import re

import numpy as np

from espire.app.task.semantic.shared import (
    _DECO_MAPPING_PATTERN,
    _DECO_TOKEN_ALL,
    _get_decoration_with_key_str,
    RefGeom,
    RefWithSpace,
    collect_rel_candidates,
    deco_space_of,
    is_near_token,
    log_invalid_arg,
    split_ref_with_space,
)
from espire.app.task.semantic.resolver import (
    with_distance_to,
)
from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.object.decoration import FixedDecoration, RigidDecoration
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.geometry.spatial_transform import OrientedBBox

_REL_DISTANCE_SORT = ("close", "close2", "far", "far2")
_RANK_DIST_PATTERN = re.compile(r"^\s*<\s*(rank_close|rank_far)\s*>\s*=\s*(\d+)\s*$")
_DIST_SORT_ALIAS = {
    "rank_close": "close2",
    "rank_far": "far2",
}

_DIST_WITHIN = re.compile(r"^<\s*dist_within\s*>\s*=\s*([\d.]+)$")
_DIST_OVER = re.compile(r"^<\s*dist_over\s*>\s*=\s*([\d.]+)$")
_DIST_RANGE = re.compile(r"^<\s*dist_range\s*>\s*=\s*\(([\d.]+)\s*,\s*([\d.]+)\)$")
_DIST_EQUAL = re.compile(r"^<\s*dist_equal\s*>\s*=\s*([\d.]+)$")

_EPS_DIST = 3e-2  # 3 cm tolerance for distance equality


def _exclude_ref_spaces(
    candidates: list[ShelfSpace],
    ref_scope: list | None,
) -> list[ShelfSpace]:
    if not candidates or not ref_scope:
        return candidates

    from espire.app.task.semantic.predicate import AtSpace

    def is_excluded(space: ShelfSpace) -> bool:
        if space in ref_scope:
            return True
        for x in ref_scope:
            if isinstance(x, RigidDecoration) and AtSpace.check_position_constraint(
                x,
                space,
            ):
                return True
        return False

    return [c for c in candidates if not is_excluded(c)]


def resolve_distance_geom(ref: RefWithSpace) -> RefGeom:
    """Resolve the geometry used for distance evaluation.

    Args:
        ref: Reference payload with optional attached shelf space.

    Returns:
        Geometry used for downstream distance computation.
    """
    ref_geom, ref_space = split_ref_with_space(ref)
    if ref_space is not None:
        return ref_space.get_obb()
    return ref_geom


def resolve_distance_ref(
    env: StudyRoomEnv,
    obj: str,
    scope: list | None = None,
    *,
    use_cell_for_near: bool = True,
) -> RefWithSpace | None:
    """Resolve a distance reference token into geometry.

    Args:
        env: Study-room environment to query.
        obj: Reference token string.
        scope: Optional explicit reference scope.
        use_cell_for_near: Whether near decoration refs should use containing cells.

    Returns:
        Resolved distance reference, or ``None`` when invalid.
    """
    if scope is not None:
        if len(scope) != 1:
            log_invalid_arg(
                "resolve_distance_ref",
                "scope",
                scope,
                ["len(scope) == 1"],
            )
            return None
        scope_0 = scope[0]
        if isinstance(scope_0, ShelfSpace):
            ref = scope_0.get_obb()
            if scope_0.cell_type == "cell":
                return (ref, scope_0)
            return ref

    if obj in ("shelf", "shelf_rel"):
        return env.shelf.get_obb()
    if obj in ("table", "table_rel"):
        return env.table.get_obb()
    if obj == "view":
        cam = env.camera_manager.get_camera(env.get_world_view_name())
        return cam.get_world_pose()[0]
    if obj == "absolute":
        return np.array([0.0, 0.0, 0.0])
    if _DECO_MAPPING_PATTERN.match(obj):
        real_obj = _get_decoration_with_key_str(env, obj)
        if real_obj is None:
            return None
        space = deco_space_of(env, real_obj)
        pos = real_obj.get_obb().center
        pos = np.array(pos, copy=True)
        if isinstance(real_obj, FixedDecoration):
            pos[2] = real_obj.size_z
        if space is not None and space.cell_type == "cell":
            if is_near_token(obj) and not use_cell_for_near:
                return pos
            return (pos, space)
        return pos

    log_invalid_arg(
        "resolve_distance_ref",
        "obj",
        obj,
        ["shelf", "shelf_rel", "table", "table_rel", "view", *_DECO_TOKEN_ALL],
    )
    return None


def dist_rank_filter(
    a: str,
    b: str,
    mode: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Filter candidates by ranked distance to a reference.

    Args:
        a: Subject token.
        b: Reference token.
        mode: Distance selector token such as ``close`` or ``<rank_far>=2``.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.

    Returns:
        Candidates selected by the requested distance rank.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    candidates = collect_rel_candidates(
        a, b, "rel_with_distance_sort", env, scope_1, scope_2
    )
    if not candidates:
        return []

    if a in ("space", "cell"):
        ref_scope = scope_2
        if ref_scope is None:
            if _DECO_MAPPING_PATTERN.match(b) is not None:
                ref_obj = _get_decoration_with_key_str(env, b)
                ref_scope = [ref_obj] if ref_obj else []
            else:
                ref_scope = []
        candidates = _exclude_ref_spaces(candidates, ref_scope)
        if not candidates:
            return []

    ref = resolve_distance_ref(env, b, scope_2, use_cell_for_near=False)
    if ref is None:
        return []

    ref_geom = resolve_distance_geom(ref)

    if m := _RANK_DIST_PATTERN.match(mode):
        token = m.group(1)
        rank_idx = int(m.group(2)) - 1
        if rank_idx < 0:
            log_invalid_arg("rel_with_distance_select", "rank", mode)
            return []
        if token == "rank_close":
            reverse, k = False, rank_idx
        else:
            reverse, k = True, rank_idx
    else:
        mode = _DIST_SORT_ALIAS.get(mode, mode)
        match mode:
            case "close":
                reverse, k = False, 0
            case "close2":
                reverse, k = False, 1
            case "far":
                reverse, k = True, 0
            case "far2":
                reverse, k = True, 1
            case _:
                log_invalid_arg(
                    "rel_with_distance_select",
                    "mode",
                    mode,
                    [
                        "close",
                        "close2",
                        "far",
                        "far2",
                        "<rank_close>=k",
                        "<rank_far>=k",
                    ],
                )
                return []
    pairs = with_distance_to(candidates, ref_geom)
    if not pairs or k >= len(pairs):
        log_invalid_arg("rel_with_distance_select", "index", k)
        return []

    pairs.sort(key=lambda x: x[1], reverse=reverse)
    target_dist = pairs[k][1]
    eps = _EPS_DIST

    return [obj for obj, dist in pairs if abs(dist - target_dist) <= eps]


def dist_height_overlap_filter(
    a: str,
    b: str,
    d: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Filter candidates by vertical overlap with a distance reference.

    Args:
        a: Subject token.
        b: Reference token.
        d: Distance condition token.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.

    Returns:
        Candidates whose vertical span overlaps the reference height.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    candidates = collect_rel_candidates(
        a, b, "rel_with_distance_select", env, scope_1, scope_2
    )
    if not candidates:
        return []

    if a in ("space", "cell"):
        ref_scope = scope_2
        if ref_scope is None:
            if _DECO_MAPPING_PATTERN.match(b) is not None:
                ref_obj = _get_decoration_with_key_str(env, b)
                ref_scope = [ref_obj] if ref_obj else []
            else:
                ref_scope = []
        candidates = _exclude_ref_spaces(candidates, ref_scope)
        if not candidates:
            return []

    ref = resolve_distance_ref(env, b, scope_2)
    if ref is None:
        return []

    ref_geom = resolve_distance_geom(ref)

    result = []
    for c in candidates:
        pos = c.get_world_pose()[0]
        h_min, h_max = pos[2] - c.height / 2, pos[2] + c.height / 2
        if isinstance(ref_geom, OrientedBBox):
            r_h = ref_geom.center[2]
        else:
            r_h = ref_geom[2]
        if r_h < h_min or r_h > h_max:
            continue
        result.append(c)
    return result


def dist_range_filter(
    a: str,
    b: str,
    cond: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Filter candidates by a distance range condition.

    Args:
        a: Subject token.
        b: Reference token.
        cond: Distance condition token such as ``<dist_within>=0.5``.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Optional study-room environment.

    Returns:
        Candidates satisfying the requested distance condition.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    candidates = collect_rel_candidates(
        a, b, "rel_with_distance_filter", env, scope_1, scope_2
    )
    if not candidates:
        return []

    if a in ("space", "cell"):
        ref_scope = scope_2
        if ref_scope is None:
            if _DECO_MAPPING_PATTERN.match(b) is not None:
                ref_obj = _get_decoration_with_key_str(env, b)
                ref_scope = [ref_obj] if ref_obj else []
            else:
                ref_scope = []
        candidates = _exclude_ref_spaces(candidates, ref_scope)
        if not candidates:
            return []

    ref = resolve_distance_ref(env, b, scope_2)
    if ref is None:
        return []
    ref_geom = resolve_distance_geom(ref)

    pairs = with_distance_to(candidates, ref_geom)
    if not pairs:
        return []

    if m := _DIST_WITHIN.match(cond):
        t = float(m.group(1))
        return [obj for obj, dist in pairs if dist <= t + _EPS_DIST]
    if m := _DIST_OVER.match(cond):
        t = float(m.group(1))
        return [obj for obj, dist in pairs if dist >= t - _EPS_DIST]
    if m := _DIST_RANGE.match(cond):
        t0, t1 = float(m.group(1)), float(m.group(2))
        lo, hi = min(t0, t1), max(t0, t1)
        return [obj for obj, dist in pairs if (lo - _EPS_DIST) <= dist <= (hi + _EPS_DIST)]
    if m := _DIST_EQUAL.match(cond):
        t = float(m.group(1))
        return [obj for obj, dist in pairs if abs(dist - t) <= _EPS_DIST]

    log_invalid_arg(
        "rel_with_distance_filter",
        "cond",
        cond,
        ["dist_within=<v>", "dist_over=<v>", "dist_range=(v1,v2)", "dist_equal=<v>"],
    )
    return []
