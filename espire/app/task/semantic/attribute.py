"""Semantic attribute filters for books, spaces, and occupancy states."""

import re
from typing import Any

import numpy as np

from espire.app.task.semantic.shared import (
    all_cells,
    books_in_space,
    books_on_table,
    decorations_in_space,
    exclude_occupied_virtual,
    log_invalid_arg,
    split_spaces,
)
from espire.app.task.semantic.resolver import (
    _SIZE_RANGE_RADIUS,
    _TILT_ANGLE_TOLERANCE,
    empty_spaces,
    get_book_tilt_angle,
    is_placeable_space,
    partial_spaces,
)
from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.asset import AssetLoader
from espire.simulation.utils.book import get_current_face_normal

LAYER_TOKENS = {"layer_top", "layer_middle", "layer_bottom"}


def filter_cell_only(
    candidates: list[ShelfSpace], *, cell_only: bool
) -> list[ShelfSpace]:
    """Optionally restrict candidates to physical shelf cells.

    Args:
        candidates: Shelf-space candidates to filter.
        cell_only: Whether to keep only physical cells.

    Returns:
        Filtered shelf-space candidates.
    """
    if not candidates or not cell_only:
        return candidates
    return [s for s in candidates if s.cell_type == "cell"]


def space_of_occupied_type(
    key: str,
    scope: list[ShelfSpace] | None = None,
    *,
    env: StudyRoomEnv | None = None,
    cell_only: bool = False,
):
    """Filter shelf spaces by occupancy token.

    Args:
        key: Occupancy token such as ``empty`` or ``available``.
        scope: Optional shelf-space scope to filter.
        env: Optional study-room environment.
        cell_only: Whether to keep only physical cells.

    Returns:
        Shelf spaces matching the requested occupancy token.
    """
    if env is None:
        env = get_current_env()

    if key == "empty":
        result = exclude_occupied_virtual(env, empty_spaces(env, scope))
        return filter_cell_only(result, cell_only=cell_only)
    if key == "non-empty":
        result = exclude_occupied_virtual(env, partial_spaces(env, scope))
        return filter_cell_only(result, cell_only=cell_only)
    if key == "available":
        if scope is not None:
            units = scope
        else:
            units = split_spaces(env)
        result = []
        for space in units:
            ok, _, _ = is_placeable_space(env, space)
            if ok:
                result.append(space)
        return filter_cell_only(result, cell_only=cell_only)

    log_invalid_arg(
        "space_of_occupied_type",
        "key",
        key,
        ["empty", "non-empty", "available", "crowded"],
    )


_BOOK_COUNT = re.compile(r"<count>=(\d+)")
_BOOK_COUNT_FEWER = re.compile(r"<count_fewer>=(\d+)")
_BOOK_COUNT_MORE = re.compile(r"<count_more>=(\d+)")


def space_with_count(
    key: str,
    scope: list[ShelfSpace] | None = None,
    *,
    env: StudyRoomEnv | None = None,
    cell_only: bool = False,
):
    """Filter shelf spaces by book-count token.

    Args:
        key: Count token such as ``<count>=n`` or ``<count_more>=n``.
        scope: Optional shelf-space scope to filter.
        env: Optional study-room environment.
        cell_only: Whether to keep only physical cells.

    Returns:
        Shelf spaces matching the requested count condition.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    if scope is not None:
        units = scope
    else:
        units = split_spaces(env)
    units = exclude_occupied_virtual(env, units)
    units = filter_cell_only(units, cell_only=cell_only)

    counts: list[tuple[ShelfSpace, int]] = []
    for c in units:
        books = books_in_space(env, c)
        if not books:
            continue
        decos = decorations_in_space(env, c)
        ok, _, _ = is_placeable_space(env, c, books=books, decos=decos)
        if ok:
            counts.append((c, len(books)))

    if m := _BOOK_COUNT.match(key):
        t = int(m.group(1))
        if t == 0:
            return []
        return [c for c, n in counts if n == t]

    if m := _BOOK_COUNT_FEWER.match(key):
        t = int(m.group(1))
        return [c for c, n in counts if n < t]

    if m := _BOOK_COUNT_MORE.match(key):
        t = int(m.group(1))
        return [c for c, n in counts if n > t]

    log_invalid_arg(
        "space_with_count",
        "key",
        key,
        ["<count>=(n)", "<count_fewer>=(n)", "<count_more>=(n)"],
    )
    return []


def book_of_place_type(
    key: str,
    scope: list[Any] | None = None,
    *,
    env: StudyRoomEnv | None = None,
    tilt_degree_threshold: float = 10.0,
    facing_degree_threshold: float = 60.0,
):
    """Filter table books by pose and facing category.

    Args:
        key: Place-type token such as ``vertical`` or ``front_facing``.
        scope: Optional book scope to filter.
        env: Optional study-room environment.
        tilt_degree_threshold: Tilt threshold in degrees for vertical/flat tests.
        facing_degree_threshold: Facing threshold in degrees for cover/spine tests.

    Returns:
        Books matching the requested place-type token.
    """
    if scope is not None:
        candidates = scope
    else:
        candidates = books_on_table(env=env)
    if not candidates:
        return []

    up = (0.0, 0.0, 1.0)
    back = (-1.0, 0.0, 0.0)

    def _angle_deg(a, b) -> float:
        """Angle between two vectors in degrees."""
        na = np.linalg.norm(np.asarray(a))
        nb = np.linalg.norm(np.asarray(b))
        cos = np.dot(a, b) / (na * nb)
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    if key == "vertical":

        def cond(b: Book) -> bool:
            """Return True if the book is nearly vertical."""
            return (
                _angle_deg(get_current_face_normal(b, BookFace.TOP_EDGE), up)
                <= tilt_degree_threshold
            )

    elif key == "tilted":

        def cond(b: Book) -> bool:
            """Return True if the book is moderately tilted relative to +Z."""
            a = _angle_deg(get_current_face_normal(b, BookFace.TOP_EDGE), up)
            return tilt_degree_threshold <= a < 90.0 - tilt_degree_threshold

    elif key == "flat":

        def cond(b: Book) -> bool:
            """Return True if the book lies roughly flat."""
            a = _angle_deg(get_current_face_normal(b, BookFace.TOP_EDGE), up)
            return 90.0 - tilt_degree_threshold <= a <= 90.0

    elif key == "front_facing":

        def cond(b: Book) -> bool:
            """Return True if the book front cover faces the camera."""
            return (
                _angle_deg(get_current_face_normal(b, BookFace.FRONT_COVER), back)
                <= facing_degree_threshold
            )

    elif key == "spine_facing":

        def cond(b: Book) -> bool:
            """Return True if the book spine faces the camera."""
            return (
                _angle_deg(get_current_face_normal(b, BookFace.SPINE), back)
                <= facing_degree_threshold
            )

    else:
        log_invalid_arg(
            "book_of_place_type",
            "key",
            key,
            allowed=["vertical", "tilted", "flat", "front_facing", "spine_facing"],
        )
        return []

    return [b for b in candidates if cond(b)]


def book_of_size(
    key: str, scope: list[Any] | None = None, *, env: StudyRoomEnv | None = None
):
    """Filter books by coarse size bucket.

    Args:
        key: Size bucket token such as ``large`` or ``small``.
        scope: Optional book scope to filter.
        env: Optional study-room environment.

    Returns:
        Books assigned to the requested size bucket.
    """
    if scope is not None:
        candidates = scope
    else:
        candidates = books_on_table(env=env)
    if not candidates:
        return []

    books_by_cat: dict[str, list[Book]] = {"large": [], "medium": [], "small": []}
    for b in candidates:
        cat = AssetLoader.classify_book_size(b.height, b.width, b.thickness)
        books_by_cat[cat].append(b)

    present_cats = [c for c, lst in books_by_cat.items() if lst]
    if len(present_cats) == 1:
        return []

    if len(present_cats) == 3:
        return books_by_cat[key]

    if key == "large":
        if len(books_by_cat["large"]) > 0:
            return books_by_cat["large"]
        else:
            return books_by_cat["medium"]
    if key == "small":
        if len(books_by_cat["small"]) > 0:
            return books_by_cat["small"]
        else:
            return books_by_cat["medium"]

    log_invalid_arg("book_of_size", "key", key, ["large", "medium", "small"])
    return []


def book_with_height(
    height: float, scope: list | None = None, *, env: StudyRoomEnv | None = None
):
    """Filter books by target height.

    Args:
        height: Target book height in meters.
        scope: Optional book scope to filter.
        env: Optional study-room environment.

    Returns:
        Books whose height matches the target within tolerance.
    """
    if scope is not None:
        candidates = scope
    else:
        candidates = books_on_table(env=env)
    if not candidates:
        return []
    return [b for b in candidates if abs(b.height - height) <= _SIZE_RANGE_RADIUS]


def book_with_width(
    width: float, scope: list | None = None, *, env: StudyRoomEnv | None = None
):
    """Filter books by target width.

    Args:
        width: Target book width in meters.
        scope: Optional book scope to filter.
        env: Optional study-room environment.

    Returns:
        Books whose width matches the target within tolerance.
    """
    if scope is not None:
        candidates = scope
    else:
        candidates = books_on_table(env=env)
    if not candidates:
        return []
    return [b for b in candidates if abs(b.width - width) <= _SIZE_RANGE_RADIUS]


def book_with_tilt_angle(
    angle_deg: float,
    scope: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
    tol: float = _TILT_ANGLE_TOLERANCE,
):
    """Filter books by target tilt angle.

    Args:
        angle_deg: Target tilt angle in degrees.
        scope: Optional book scope to filter.
        env: Optional study-room environment.
        tol: Allowed tilt-angle tolerance in degrees.

    Returns:
        Books whose tilt angle matches the target within tolerance.
    """
    if scope is not None:
        candidates = scope
    else:
        candidates = books_on_table(env=env)
    if not candidates:
        return []
    return [b for b in candidates if abs(get_book_tilt_angle(b) - angle_deg) <= tol]


def space_with_height(
    height: float,
    scope: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
    cell_only: bool = False,
):
    """Filter shelf spaces by height.

    Args:
        height: Target shelf-space height in meters.
        scope: Optional shelf-space scope to filter.
        env: Optional study-room environment.
        cell_only: Whether to keep only physical cells.

    Returns:
        Shelf spaces whose height matches the target within tolerance.
    """
    if env is None:
        env = get_current_env()

    if scope is not None:
        candidates = scope
    else:
        candidates = split_spaces(env=env)
    candidates = exclude_occupied_virtual(env, candidates)
    candidates = filter_cell_only(candidates, cell_only=cell_only)
    if not candidates:
        return []
    result = []
    for s in candidates:
        if abs(s.height - height) > _SIZE_RANGE_RADIUS:
            continue
        ok, _, _ = is_placeable_space(env, s)
        if ok:
            result.append(s)
    return result


def space_with_width(
    width: float,
    scope: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
    cell_only: bool = False,
):
    """Filter shelf spaces by width.

    Args:
        width: Target shelf-space width in meters.
        scope: Optional shelf-space scope to filter.
        env: Optional study-room environment.
        cell_only: Whether to keep only physical cells.

    Returns:
        Shelf spaces whose width matches the target within tolerance.
    """
    if env is None:
        env = get_current_env()

    if scope is not None:
        candidates = scope
    else:
        candidates = split_spaces(env=env)
    candidates = exclude_occupied_virtual(env, candidates)
    candidates = filter_cell_only(candidates, cell_only=cell_only)
    if not candidates:
        return []
    result = []
    for s in candidates:
        if abs(s.width - width) > _SIZE_RANGE_RADIUS:
            continue
        ok, _, _ = is_placeable_space(env, s)
        if ok:
            result.append(s)
    return result


def space_with_altitude(
    height: float,
    scope: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
    cell_only: bool = False,
):
    """Filter shelf spaces that cover a target world height.

    Args:
        height: Target world height in meters.
        scope: Optional shelf-space scope to filter.
        env: Optional study-room environment.
        cell_only: Whether to keep only physical cells.

    Returns:
        Shelf spaces whose vertical span covers the target height.
    """
    if env is None:
        env = get_current_env()

    if scope is not None:
        candidates = scope
    else:
        candidates = split_spaces(env=env)
    candidates = exclude_occupied_virtual(env, candidates)
    candidates = filter_cell_only(candidates, cell_only=cell_only)
    if not candidates:
        return []
    result = []
    for s in candidates:
        pos, _ = s.get_world_pose()
        lower = pos[2] - s.height / 2
        upper = pos[2] + s.height / 2
        if lower <= height <= upper:
            ok, _, _ = is_placeable_space(env, s)
            if ok:
                result.append(s)
    return result


def space_with_index(
    index: tuple[int, int],
    scope: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
):
    """Filter cell spaces by row and column index.

    Args:
        index: Target ``(row, col)`` index pair.
        scope: Optional shelf-space scope to filter.
        env: Optional study-room environment.

    Returns:
        Cell spaces whose inclusive row and column span contains the index.
    """
    if env is None:
        env = get_current_env()

    if scope is not None:
        candidates = scope
    else:
        candidates = split_spaces(env=env)
    candidates = exclude_occupied_virtual(env, candidates)
    candidates = [s for s in candidates if s.cell_type == "cell"]

    result = []
    for s in candidates:
        if (
            s.row_idx[0] <= index[0] <= s.row_idx[1]
            and s.col_idx[0] <= index[1] <= s.col_idx[1]
        ):
            ok, _, _ = is_placeable_space(env, s)
            if ok:
                result.append(s)
    return result


def row_layer_lookup(env: StudyRoomEnv) -> tuple[int, int]:
    """Resolve bottom and top shelf rows from cell heights.

    Args:
        env: Study-room environment to query.

    Returns:
        Pair of ``(bottom_row, top_row)`` indices.
    """
    if not env.shelf.cells:
        return (0, 0)
    row_to_z: dict[int, list[float]] = {}
    for c in env.shelf.cells:
        row = c.row_idx[0]
        z = float(c.get_world_pose()[0][2])
        row_to_z.setdefault(row, []).append(z)
    avg_z = {r: sum(zs) / len(zs) for r, zs in row_to_z.items()}
    top_row = max(avg_z, key=avg_z.get)
    bottom_row = min(avg_z, key=avg_z.get)
    return (bottom_row, top_row)


def space_with_layer(
    layer: str,
    scope: list | None = None,
    *,
    env: StudyRoomEnv | None = None,
    as_cell: bool = False,
):
    """Filter shelf spaces by logical layer token.

    Args:
        layer: Layer token such as ``layer_top`` or ``layer_middle``.
        scope: Optional shelf-space scope to filter.
        env: Optional study-room environment.
        as_cell: Whether to evaluate only physical cells.

    Returns:
        Shelf spaces matching the requested layer token.
    """
    if env is None:
        env = get_current_env()
        assert isinstance(env, StudyRoomEnv)

    if scope is not None:
        candidates = scope
    else:
        candidates = all_cells(env) if as_cell else split_spaces(env)
    candidates = exclude_occupied_virtual(env, candidates)
    candidates = filter_cell_only(candidates, cell_only=as_cell)

    if not candidates:
        return []

    bottom_row, top_row = row_layer_lookup(env)

    def labels_for(space: ShelfSpace) -> set[str]:
        """Label a space according to whether it spans top/middle/bottom rows."""
        row_lo, row_hi = space.row_idx
        labels: set[str] = set()
        if row_lo <= bottom_row <= row_hi:
            labels.add("layer_bottom")
        if row_lo <= top_row <= row_hi:
            labels.add("layer_top")
        if not labels:
            labels.add("layer_middle")
        return labels

    result = []
    for s in candidates:
        if layer not in labels_for(s):
            continue
        ok, _, _ = is_placeable_space(env, s)
        if ok:
            result.append(s)
    return result
