"""Semantic filter registration for attribute and relation tokens."""

import re
from typing import Literal, get_args

from espire.app.task.semantic.attribute import (
    LAYER_TOKENS,
    book_of_place_type,
    book_of_size,
    book_with_height,
    book_with_tilt_angle,
    book_with_width,
    space_of_occupied_type,
    space_with_altitude,
    space_with_count,
    space_with_height,
    space_with_index,
    space_with_layer,
    space_with_width,
)
from espire.app.task.semantic.distance import (
    _DIST_EQUAL,
    _DIST_OVER,
    _DIST_RANGE,
    _DIST_WITHIN,
    _RANK_DIST_PATTERN,
    _REL_DISTANCE_SORT,
    dist_height_overlap_filter,
    dist_range_filter,
    dist_rank_filter,
)
from espire.app.task.semantic.shared import log_invalid_arg
from espire.app.task.semantic.orientation import (
    _OCLOCK_PATTERN,
    _ORI_DIRECTION_BASE,
    ori_axis_filter,
    ori_oclock_filter,
)
from espire.app.task.semantic.parsing import sym_filter
from espire.app.task.semantic.relationship import (
    _RANK_ORI_PATTERN,
    _REL_DIRECTION_BASE,
    _REL_DIRECTION_SORT,
    _REL_SHELF_SORT,
    rel_axis_rank_most,
    rel_axis_rank_shelf,
    rel_between,
    rel_dir_filter,
)
from espire.simulation.env.study_room import StudyRoomEnv

_PICK_ORIENTATION = Literal["vertical", "tilted", "flat"]
_PICK_SIZE = Literal["small", "medium", "large"]
_PLACE_OCCUPANCY = Literal["empty", "crowded", "non-empty", "available"]

_BARE_TOKEN_PATTERN = re.compile(r"^\s*<\s*([A-Za-z0-9_+\-]+)\s*>\s*$")


def _normalize_rel_token(token: str) -> str:
    """Allow bare angle-bracket tokens like `<rank_most_y+>` by stripping brackets.

    We keep tokens that already contain an '=' intact so rank patterns still match
    the explicit forms like `<rank_most_y+>=2`.
    """
    if "=" in token:
        return token
    if m := _BARE_TOKEN_PATTERN.match(token):
        return m.group(1)
    return token


@sym_filter()
def has_attr(
    a: str,
    v: str,
    scope: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
    is_generation: bool = False,
):
    """Symbolic HasAttr filter for books/spaces in new template env."""
    if a == "book":
        if v in get_args(_PICK_ORIENTATION):
            return book_of_place_type(v, scope, env=env)
        if v in get_args(_PICK_SIZE):
            return book_of_size(v, scope, env=env)
        if v.startswith("<book_height>="):
            val = float(v[len("<book_height>=") :])
            return book_with_height(val, scope, env=env)
        if v.startswith("<book_width>="):
            val = float(v[len("<book_width>=") :])
            return book_with_width(val, scope, env=env)
        if v.startswith("<tilt_angle>="):
            val = float(v[len("<tilt_angle>=") :])
            return book_with_tilt_angle(val, scope, env=env)
        log_invalid_arg("has_attr", "v", v)
        return None
    elif (a == "space") or (a == "cell"):
        cell_only = a == "cell"
        if v in get_args(_PLACE_OCCUPANCY):
            return space_of_occupied_type(v, scope, env=env, cell_only=cell_only)
        if v in LAYER_TOKENS:
            return space_with_layer(v, scope, env=env, as_cell=cell_only)
        if v.startswith("<count>="):
            return space_with_count(v, scope, env=env, cell_only=cell_only)
        if v.startswith("<count_fewer>="):
            return space_with_count(v, scope, env=env, cell_only=cell_only)
        if v.startswith("<count_more>="):
            return space_with_count(v, scope, env=env, cell_only=cell_only)
        if v.startswith("<space_height>="):
            val = float(v[len("<space_height>=") :])
            return space_with_height(val, scope, env=env, cell_only=cell_only)
        if v.startswith("<space_width>="):
            val = float(v[len("<space_width>=") :])
            return space_with_width(val, scope, env=env, cell_only=cell_only)
        if v.startswith("<space_altitude>="):
            val = float(v[len("<space_altitude>=") :])
            return space_with_altitude(val, scope, env=env, cell_only=cell_only)
        if v.startswith("<space_row_col>="):
            tuple_str = v[len("<space_row_col>=") :]
            row_str, col_str = tuple_str.strip("()").split(",")
            row, col = int(row_str), int(col_str)
            return space_with_index((row, col), scope, env=env)
        log_invalid_arg("has_attr", "v", v)
        return None

    log_invalid_arg("has_attr", "a", a, ["book"])
    return None


@sym_filter()
def rel_with(
    a: str,
    b: str,
    d: str,
    scope_1: list | None = None,
    scope_2: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
    is_generation: bool = False,
):
    """Dispatch RelWith relations across distance/orientation/between variants."""
    norm_d = _normalize_rel_token(d)

    if norm_d == "between":
        return rel_between(a, b, scope_1, scope_2, env=env)
    if norm_d in _ORI_DIRECTION_BASE:
        return ori_axis_filter(
            a, b, norm_d, scope_1, scope_2, env=env, is_generation=is_generation
        )
    if norm_d in _REL_DIRECTION_BASE:
        return rel_dir_filter(a, b, norm_d, scope_1, scope_2, env=env)
    rank_match = _RANK_ORI_PATTERN.match(norm_d)
    if norm_d in _REL_DIRECTION_SORT or norm_d in _REL_SHELF_SORT or rank_match:
        if rank_match:
            token = rank_match.group(1)
            if token.startswith("rank_shelf_"):
                return rel_axis_rank_shelf(
                    a, b, norm_d, scope_1, scope_2, env=env
                )
        if norm_d in _REL_DIRECTION_SORT and norm_d.startswith("rank_shelf_"):
            return rel_axis_rank_shelf(
                a, b, norm_d, scope_1, scope_2, env=env
            )
        if norm_d in _REL_SHELF_SORT:
            return rel_axis_rank_shelf(a, b, norm_d, scope_1, scope_2, env=env)
        return rel_axis_rank_most(a, b, norm_d, scope_1, scope_2, env=env)
    if _OCLOCK_PATTERN.match(norm_d):
        return ori_oclock_filter(a, b, norm_d, scope_1, scope_2, env=env)
    if norm_d in _REL_DISTANCE_SORT or _RANK_DIST_PATTERN.match(norm_d):
        return dist_rank_filter(a, b, norm_d, scope_1, scope_2, env=env)
    if any(
        pat.match(norm_d)
        for pat in (_DIST_WITHIN, _DIST_OVER, _DIST_RANGE, _DIST_EQUAL)
    ):
        return dist_range_filter(a, b, norm_d, scope_1, scope_2, env=env)
    if norm_d == "height_equal":
        return dist_height_overlap_filter(a, b, d, scope_1, scope_2, env=env)

    log_invalid_arg("rel_with", "d", d)

    return []
