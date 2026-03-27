"""Shared helpers for semantic task grounding and relation lookup."""

import re
from typing import Any, Literal

import numpy as np

from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.book import Book
from espire.simulation.env.object.decoration import FixedDecoration, RigidDecoration
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.geometry.spatial_transform import OrientedBBox, to_axes
from espire.simulation.utils.shelf import PanelSplitter
from espire.utils.logger import get_logger

LOGGER = get_logger(__name__)

EPS_AXIS = 3e-2  # 3 cm tolerance for axis comparisons
EPS_ORI_RANK = 1e-2  # 1 cm tolerance for orientation ranking/grouping

# Reference types returned by *_resolve_ref_for_rel_*:
# - ref geometry for distance: OrientedBBox or np.ndarray (world point)
# - ref geometry for orientation: (position np.ndarray, rotation matrix)
# - when the ref belongs to a shelf cell, we return (ref_geometry, ShelfSpace)
RefGeom = OrientedBBox | np.ndarray | tuple[np.ndarray, np.ndarray]
RefWithSpace = RefGeom | tuple[RefGeom, ShelfSpace]


def _get_env() -> StudyRoomEnv:
    """Get current env and ensure it is StudyRoomEnv."""
    env = get_current_env()
    assert isinstance(env, StudyRoomEnv)
    return env


_SPACE_CACHE_ATTR = "_semantic_space_cache"
_POSE_CACHE_PRECISION = 3


def _pose_cache_key(obj: UsdObject) -> tuple[float, ...]:
    """Round pose values for stable cache keys."""
    pos, ori = obj.get_world_pose()
    values = [*pos, *ori]
    return tuple(round(float(v), _POSE_CACHE_PRECISION) for v in values)


def _get_space_cache(env: StudyRoomEnv) -> dict:
    """Fetch (or initialize) the shared cache container on the env."""
    cache = getattr(env, _SPACE_CACHE_ATTR, None)
    if cache is None:
        cache = {
            "book_objects": [],
            "book_poses": {},
            "book_by_space": {},
            "book_by_object": {},
            "deco_objects": [],
            "deco_poses": {},
            "deco_by_space": {},
            "deco_by_object": {},
        }
        setattr(env, _SPACE_CACHE_ATTR, cache)
    return cache


def _refresh_space_cache(
    env: StudyRoomEnv, *, kind: Literal["book", "deco"], objects: list[UsdObject]
) -> tuple[list[UsdObject], dict[ShelfSpace, list[UsdObject]]]:
    """Ensure cache for the given kind is up to date and return (objects, by_space)."""
    cache = _get_space_cache(env)
    prefix = f"{kind}_"
    poses_key = prefix + "poses"
    objects_key = prefix + "objects"
    by_space_key = prefix + "by_space"
    by_object_key = prefix + "by_object"

    prev_objects: list[UsdObject] = cache.get(objects_key, [])
    prev_poses: dict[str, tuple[float, ...]] = cache.get(poses_key, {})
    changed = len(prev_objects) != len(objects)
    if not changed:
        for obj in objects:
            if prev_poses.get(obj.name) != _pose_cache_key(obj):
                changed = True
                break

    if changed:
        cache[objects_key] = objects
        cache[poses_key] = {obj.name: _pose_cache_key(obj) for obj in objects}
        cache[by_space_key] = {}
        cache[by_object_key] = {}

    return cache[objects_key], cache[by_space_key]


def invalidate_space_cache(env: StudyRoomEnv):
    """Drop cached space occupancy data.

    Args:
        env: Study-room environment whose cache should be invalidated.
    """
    if hasattr(env, _SPACE_CACHE_ATTR):
        delattr(env, _SPACE_CACHE_ATTR)


def get_root_panel(space: ShelfSpace) -> ShelfSpace | None:
    """Resolve the top-level panel ancestor for a shelf space.

    Args:
        space: Shelf space whose panel ancestry should be inspected.

    Returns:
        Top-level panel ancestor, or ``None`` when absent.
    """
    cur = space
    visited = set()
    while isinstance(cur, ShelfSpace) and cur.parent is not None and cur not in visited:
        visited.add(cur)
        cur = cur.parent
    if isinstance(cur, ShelfSpace) and cur.cell_type == "panel":
        return cur
    return None


def books_on_table(*, env: StudyRoomEnv | None = None) -> list[Book]:
    """Get books currently resting on the table.

    Args:
        env: Optional study-room environment. Uses the current env when omitted.

    Returns:
        Books whose centers lie on the table surface.
    """
    if env is None:
        env = _get_env()
    # HACK table always facing front
    cx, cy = env.table.center_x, env.table.center_y
    x_r = (cx - env.table.size_x / 2, cx + env.table.size_x / 2)
    y_r = (cy - env.table.size_y / 2, cy + env.table.size_y / 2)
    books: list[Book] = list(env.books.values())
    result = []
    for b in books:
        pos = b.get_world_pose()[0]
        if x_r[0] <= pos[0] <= x_r[1] and y_r[0] <= pos[1] <= y_r[1]:
            result.append(b)
    return result


SplitType = Literal["direct", "view", "middle"]


def books_in_space(env: StudyRoomEnv, c: ShelfSpace) -> list[Book]:
    """Get books currently inside one shelf space.

    Args:
        env: Study-room environment to query.
        c: Shelf space to test.

    Returns:
        Books located inside the given shelf space.
    """
    from espire.app.task.semantic.predicate import AtSpace

    books, cache_by_space = _refresh_space_cache(
        env, kind="book", objects=list(env.books.values())
    )
    if c not in cache_by_space:
        cache_by_space[c] = [
            b for b in books if AtSpace.check_position_constraint(b, c)
        ]
    return cache_by_space[c]


def decorations_in_space(env: StudyRoomEnv, c: ShelfSpace) -> list[RigidDecoration]:
    """Get decorations currently inside one shelf space.

    Args:
        env: Study-room environment to query.
        c: Shelf space to test.

    Returns:
        Decorations located inside the given shelf space.
    """
    from espire.app.task.semantic.predicate import AtSpace

    decos, cache_by_space = _refresh_space_cache(
        env,
        kind="deco",
        objects=[o for o in env._objects.values() if isinstance(o, RigidDecoration)],
    )
    cache_by_object = _get_space_cache(env)["deco_by_object"]
    if c not in cache_by_space:
        cache_by_space[c] = [
            d for d in decos if AtSpace.check_position_constraint(d, c)
        ]
        for d in cache_by_space[c]:
            cache_by_object.setdefault(d.name, c)
    return cache_by_space[c]


def deco_space_of(env: StudyRoomEnv, deco: RigidDecoration) -> ShelfSpace | None:
    """Resolve the shelf space containing one decoration.

    Args:
        env: Study-room environment to query.
        deco: Decoration to locate.

    Returns:
        Shelf space containing the decoration, or None when not found.
    """
    if not isinstance(deco, RigidDecoration):
        return None
    decos, _ = _refresh_space_cache(
        env,
        kind="deco",
        objects=[o for o in env._objects.values() if isinstance(o, RigidDecoration)],
    )
    if deco not in decos:
        return None
    cache_by_object = _get_space_cache(env)["deco_by_object"]
    key = deco.name
    if key in cache_by_object:
        return cache_by_object[key]
    for space in split_spaces(env):
        decorations_in_space(env, space)
        if key in cache_by_object:
            return cache_by_object[key]
    cache_by_object[key] = None
    return None


def split_spaces(env: StudyRoomEnv, split_type: SplitType = "direct"):
    """Split panel spaces into virtual sub-cells.

    Args:
        env: Study-room environment to query.
        split_type: Panel split strategy to apply.

    Returns:
        Shelf spaces after virtual splitting.
    """
    cache_key = "_split_cache"
    if hasattr(env, cache_key):
        return getattr(env, cache_key)

    candidates: list[ShelfSpace] = list(env.shelf.cells)
    for c in candidates:
        if c.cell_type != "panel":
            continue
        if c.virtual_sub_cells:
            continue
        inside_objs = books_in_space(env, c) + decorations_in_space(env, c)
        if split_type == "direct":
            splited = PanelSplitter.object_split(c, inside_objs)
        elif split_type == "view":
            cam_origin, cam_rotation = env.camera_manager.get_camera_axes(
                env.get_world_view_name()
            )
            split_y = PanelSplitter.get_split_y(env.shelf, cam_origin, cam_rotation)
            splited = PanelSplitter.side_split(c, inside_objs, split_y)
        elif split_type == "middle":
            splited = PanelSplitter.side_split(c, inside_objs)
        else:
            assert False
        c.virtual_sub_cells = c.subdivide_by_segments(splited)

    # Per-cell view: panel with virtual -> use virtuals; else use parent
    units: list[ShelfSpace] = []
    for c in candidates:
        if c.cell_type == "panel" and c.virtual_sub_cells:
            units.extend(c.virtual_sub_cells)
        else:
            units.append(c)

    setattr(env, cache_key, units)

    return units


def all_cells(env: StudyRoomEnv):
    """Return all physical shelf cells.

    Args:
        env: Study-room environment to query.

    Returns:
        Physical shelf cells excluding panels and virtual cells.
    """
    candidates: list[ShelfSpace] = list(env.shelf.cells)

    # Per-cell view: panel with virtual -> use virtuals; else use parent
    units: list[ShelfSpace] = []
    for c in candidates:
        if c.cell_type == "cell":
            units.append(c)

    return units


_TABLE_NEAR_DECO_ID = "on_table_deco"
_TABLE_DISTANT_DECO_ID = "table_back_deco"
_SHELF_NEAR_DECO_ID = "on_shelf_deco"
_SHELF_DISTANT_DECO_ID = "shelf_aside_deco"

_DECORATION_KEYS: list[str] = []  # Deprecated: use table/shelf near-far tokens instead.


def _generate_near_far_tokens() -> list[str]:
    """Generate all near/far decoration token variants (intrinsic/normal/pair)."""
    tokens: list[str] = []
    for loc in ("table", "shelf"):
        for dist in ("near", "distant"):
            base = f"{loc}_{dist}"
            tokens.extend([base, f"{base}_intrinsic", f"{base}_normal", f"{base}_pair"])
    return tokens


_NEAR_FAR_TOKENS = _generate_near_far_tokens()
_NEAR_FAR_TOKEN_PATTERN = re.compile(
    r"^(table|shelf)_(near|distant)(?:_pair)?(?:_(intrinsic|normal))?$"
)


def _near_far_base_id(loc: str, dist: str) -> str:
    """Return the decoration id prefix for a given (table/shelf, near/distant)."""
    if loc == "table":
        return _TABLE_NEAR_DECO_ID if dist == "near" else _TABLE_DISTANT_DECO_ID
    return _SHELF_NEAR_DECO_ID if dist == "near" else _SHELF_DISTANT_DECO_ID


def _parse_near_far_token(
    param_key: str,
) -> tuple[str, type[UsdObject], bool | None] | None:
    """Parse near/far token into (object_id, class, require_directed)."""
    match = _NEAR_FAR_TOKEN_PATTERN.match(param_key)
    if not match:
        return None
    loc, dist, orient = match.groups()
    obj_id = _near_far_base_id(loc, dist)
    cls: type[UsdObject] = RigidDecoration if dist == "near" else FixedDecoration
    require_directed: bool | None
    if orient is None:
        require_directed = None
    else:
        require_directed = orient == "intrinsic"
    return obj_id, cls, require_directed


def _collect_near_far_candidates(
    env: StudyRoomEnv | None, param_key: str
) -> list[RigidDecoration | FixedDecoration]:
    """Fetch decorations for table/shelf near/far tokens with directed filter applied."""
    parsed = _parse_near_far_token(param_key)
    if not parsed:
        return []
    obj_id, cls, require_directed = parsed
    candidates = _get_decorations(env, obj_id, cls)
    return _filter_directed(candidates, require_directed)


_DECO_TOKEN_ALL = _DECORATION_KEYS + _NEAR_FAR_TOKENS

_DECO_MAPPING_PATTERN = re.compile(rf"<({'|'.join(_DECO_TOKEN_ALL)})>=(\S+)")


def _get_decorations(
    env: StudyRoomEnv | None, obj_id: str, cls: type
) -> list[RigidDecoration | FixedDecoration]:
    """Fetch object by id and ensure correct class."""
    if env is None:
        env = _get_env()
    result = []
    for o_id, obj in env._objects.items():
        if (o_id == obj_id) or (o_id.startswith(f"{obj_id}_")):
            result.append(obj)
    filtered = []
    for r in result:
        if isinstance(r, cls):
            filtered.append(r)
        else:
            LOGGER.warning("Object %s is not of type %s", obj_id, cls)
    if len(filtered) == 0:
        LOGGER.warning("Object %s not found", obj_id)
    return filtered


def _filter_directed(
    objs: list[RigidDecoration | FixedDecoration], require_directed: bool | None
) -> list[RigidDecoration | FixedDecoration]:
    """Apply directed / undirected filter."""
    if not objs:
        return []
    if require_directed is None:
        return objs

    filtered = []
    for obj in objs:
        if obj.is_directed == require_directed:
            filtered.append(obj)
    return filtered


def _get_decoration_with_key_str(
    env: StudyRoomEnv, key: str
) -> RigidDecoration | FixedDecoration | None:
    """Resolve a <token>=name string to the referenced decoration object."""
    match = _DECO_MAPPING_PATTERN.match(key)
    if match is None:
        LOGGER.error("Invalid decoration key %s", key)
        return None
    obj_name = match.group(2)
    if "," in obj_name:
        obj_name = obj_name.split(",")[0]
    obj = env.get_object(obj_name)
    if obj is None:
        LOGGER.error("Decoration %s not found for key %s", obj_name, key)
        return None
    if not isinstance(obj, (RigidDecoration, FixedDecoration)):
        LOGGER.error("Object %s is not a decoration for key %s", obj_name, key)
        return None
    return obj


def log_invalid_arg(
    fn: str, arg_name: str, arg_val: Any, allowed: list[str] | None = None
):
    """Log a standardized warning for invalid filter arguments.

    Args:
        fn: Function name reporting the invalid argument.
        arg_name: Invalid argument name.
        arg_val: Invalid argument value.
        allowed: Optional list of allowed values for the argument.
    """
    if allowed is None:
        LOGGER.warning(
            "[%s] Invalid argument: %s=%r", fn, arg_name, arg_val
        )
    else:
        LOGGER.warning(
            "[%s] Invalid argument: %s=%r. Allowed: %s",
            fn,
            arg_name,
            arg_val,
            allowed,
        )


def split_ref_with_space(ref: RefWithSpace) -> tuple[RefGeom, ShelfSpace | None]:
    """Split a reference payload into geometry and optional space.

    Args:
        ref: Reference payload that may include an attached shelf space.

    Returns:
        Pair of reference geometry and optional shelf space.
    """
    if isinstance(ref, tuple) and len(ref) == 2 and isinstance(ref[1], ShelfSpace):
        return ref[0], ref[1]
    return ref, None


def _filter_same_panel_pairs(
    pairs: list[tuple[Any, np.ndarray]],
    ref_space: ShelfSpace | None,
) -> list[tuple[Any, np.ndarray]]:
    """Restrict candidate pairs to the same root panel as ref_space."""
    if not ref_space:
        return pairs
    panel_ref = get_root_panel(ref_space)
    filtered = []
    for obj, trans in pairs:
        if isinstance(obj, ShelfSpace):
            panel = get_root_panel(obj)
            if panel == panel_ref:
                filtered.append((obj, trans))
    return filtered


def resolve_between_refs(
    env: StudyRoomEnv, obj: str, scope: list | None = None
) -> list[Any]:
    """Resolve references used by between-style relations.

    Args:
        env: Study-room environment to query.
        obj: Reference token string.
        scope: Optional explicit scope values.

    Returns:
        Resolved reference objects used for between relations.
    """

    def _add_ref(val, acc: list[Any]):
        if isinstance(val, list):
            for v in val:
                _add_ref(v, acc)
            return
        if isinstance(val, str):
            val = env.get_object(val)
        if val is None:
            return
        if not isinstance(val, ShelfSpace) and not hasattr(val, "get_obb"):
            LOGGER.warning(
                "[rel_with_between] Unsupported reference type: %s", type(val)
            )
            return
        acc.append(val)

    refs: list[Any] = []
    if scope:
        for s in scope:
            _add_ref(s, refs)

    if (len(refs) < 2) and isinstance(obj, str):
        if m := _DECO_MAPPING_PATTERN.match(obj):
            names = [n.strip() for n in m.group(2).split(",") if n.strip()]
            for name in names:
                _add_ref(name, refs)

    if len(refs) < 2:
        return []

    uniq: list[Any] = []
    seen: set[str] = set()
    for r in refs:
        key = getattr(r, "name", None) or str(id(r))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return uniq




def slot_translation_from_cell(
    cell: ShelfSpace,
    ref_space: ShelfSpace | None,
    ref_axes: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Encode a cell offset in the reference frame.

    Args:
        cell: Shelf cell to encode.
        ref_space: Optional reference shelf space.
        ref_axes: Reference axes used for translation encoding.

    Returns:
        Encoded translation vector in the reference frame.
    """
    ref_row = ref_space.row_idx[0] if ref_space is not None else 0
    ref_col = ref_space.col_idx[0] if ref_space is not None else 0
    row = cell.row_idx[0]
    col = cell.col_idx[0]
    dy = ref_col - col
    dz = ref_row - row

    ref_pos, ref_rot = ref_axes
    local_t, _ = to_axes(
        cell.get_world_pose()[0], axes_origin=ref_pos, axes_rotation=ref_rot
    )

    def _axis_sign(value: float, fallback: int) -> int:
        if abs(value) > EPS_AXIS:
            return 1 if value > 0 else -1
        return fallback

    sign_y = _axis_sign(local_t[1], 1 if dy > 0 else (-1 if dy < 0 else 0))
    sign_z = _axis_sign(local_t[2], 1 if dz > 0 else (-1 if dz < 0 else 0))

    return np.array([0.0, sign_y * abs(dy), sign_z * abs(dz)], dtype=float)


def filter_shelf_near_row_candidates(
    candidates: list,
    ref_space: ShelfSpace | None,
    *,
    axis: int,
) -> list:
    """Filter shelf spaces by row relative to a shelf-near reference.

    Args:
        candidates: Candidate objects to filter.
        ref_space: Reference shelf space, when available.
        axis: Dominant relation axis.

    Returns:
        Candidates that satisfy the row-overlap rule for the relation axis.
    """
    if ref_space is None or axis not in (0, 1, 2):
        return candidates

    ref_row_min, ref_row_max = ref_space.row_idx

    def row_overlaps(space: ShelfSpace) -> bool:
        row_min, row_max = space.row_idx
        return not (row_max < ref_row_min or row_min > ref_row_max)

    want_overlap = axis in (0, 1)
    filtered = []
    for obj in candidates:
        if not isinstance(obj, ShelfSpace):
            filtered.append(obj)
            continue
        overlaps = row_overlaps(obj)
        if overlaps == want_overlap:
            filtered.append(obj)
    return filtered


def exclude_occupied_virtual(
    env: StudyRoomEnv, candidates: list[ShelfSpace]
) -> list[ShelfSpace]:
    """Drop occupied virtual shelf sub-cells.

    Args:
        env: Study-room environment to query.
        candidates: Shelf-space candidates to filter.

    Returns:
        Shelf-space candidates with occupied virtual cells removed.
    """
    if not candidates:
        return []
    filtered: list[ShelfSpace] = []
    for s in candidates:
        if s.cell_type == "virtual":
            if books_in_space(env, s) or decorations_in_space(env, s):
                continue
        filtered.append(s)
    return filtered


def is_shelf_near_token(obj: str) -> bool:
    """Check whether a token encodes a shelf-near reference.

    Args:
        obj: Reference token string.

    Returns:
        ``True`` when the token represents a shelf-near reference.
    """
    if m := _DECO_MAPPING_PATTERN.match(obj):
        return m.group(1).startswith("shelf_near")
    return False


def is_near_token(obj: str) -> bool:
    """Check whether a token encodes a near reference.

    Args:
        obj: Reference token string.

    Returns:
        ``True`` when the token represents a table-near or shelf-near reference.
    """
    if m := _DECO_MAPPING_PATTERN.match(obj):
        token = m.group(1)
        return token.startswith("table_near") or token.startswith("shelf_near")
    return False


def collect_rel_candidates(
    a: str,
    b: str,
    method_name: str,
    env: "StudyRoomEnv",
    scope: list | None = None,
    ref_scope: list | None = None,
):
    """Collect subject candidates for relation filters.

    Args:
        a: Subject token.
        b: Reference token.
        method_name: Caller name used for logging.
        env: Study-room environment to query.
        scope: Optional explicit subject scope.
        ref_scope: Optional explicit reference scope.

    Returns:
        Subject candidates for the requested relation filter.
    """
    scoped = scope is not None
    if ref_scope is None:
        if _DECO_MAPPING_PATTERN.match(b) is not None:
            ref_obj = _get_decoration_with_key_str(env, b)
            ref_scope = [ref_obj] if ref_obj else []
        else:
            ref_scope = []

    if scoped:
        candidates = scope
    elif a == "book":
        return books_on_table()
    elif a == "space":
        candidates = split_spaces(env)
    elif a == "cell":
        candidates = all_cells(env)
    else:
        log_invalid_arg(
            "collect_rel_candidates",
            "combination",
            f"({a}, {b}, {method_name})",
        )
        return []

    if (a == "space") or (a == "cell"):
        candidates = [c for c in candidates if isinstance(c, ShelfSpace)]
        if a == "cell":
            candidates = [c for c in candidates if c.cell_type == "cell"]

    if (not scoped) and ((a == "space") or (a == "cell")) and ref_scope:

        def is_excluded(space):
            from espire.app.task.semantic.predicate import AtSpace

            if space in ref_scope:
                return True
            for x in ref_scope:
                if isinstance(x, RigidDecoration) and AtSpace.check_position_constraint(
                    x, space
                ):
                    return True
            return False

        candidates = [c for c in candidates if not is_excluded(c)]

    if (not scoped) and ((a == "space") or (a == "cell")):
        candidates = exclude_occupied_virtual(env, candidates)

    return candidates


def resolve_orientation_ref(
    env: StudyRoomEnv, obj: str, scope: list | None = None
) -> RefWithSpace | None:
    """Resolve reference axes for rel_with_orientation."""
    if scope is not None:
        if len(scope) != 1:
            log_invalid_arg(
                "resolve_orientation_ref",
                "scope",
                scope,
                ["len(scope) == 1"],
            )
            return None
        scope_0 = scope[0]
        if isinstance(scope_0, ShelfSpace):
            cam_name = env.get_world_view_name()
            cam_refer = env.camera_manager.get_camera_axes(cam_name)
            pos = scope_0.get_world_pose()[0]
            axes = (pos, cam_refer[1])
            if scope_0.cell_type == "cell":
                return (axes, scope_0)
            return axes

    cam_name = env.get_world_view_name()
    cam_origin, cam_rotation = env.camera_manager.get_camera_axes(cam_name)

    if obj == "shelf":
        refer = env.shelf.get_axes()
        refer[0][2] = (env.shelf.height + env.shelf.base_height) / 2
        return refer
    if obj == "shelf_rel":
        origin = np.array(env.shelf.get_world_pose()[0], copy=True)
        origin[2] = (env.shelf.height + env.shelf.base_height) / 2
        return (origin, cam_rotation)
    if obj == "table":
        refer = env.table.get_axes()
        refer[0][2] = env.table.height
        return refer
    if obj == "table_rel":
        table_origin = env.table.get_world_pose()[0]
        table_origin[2] = env.table.height
        return (table_origin, cam_rotation)
    if obj == "view":
        return (cam_origin, cam_rotation)
    if obj == "absolute":
        origin = np.array([0.0, 0.0, 0.0])
        return (origin, np.eye(3))
    if _DECO_MAPPING_PATTERN.match(obj):
        real_obj = _get_decoration_with_key_str(env, obj)
        if real_obj is None:
            return None
        space = deco_space_of(env, real_obj)
        if real_obj.is_directed:
            refer = real_obj.get_axes()
            if isinstance(real_obj, FixedDecoration):
                refer[0][2] = real_obj.size_z
        else:
            refer = (real_obj.get_obb().center, cam_rotation)
            if isinstance(real_obj, FixedDecoration):
                refer[0][2] = real_obj.size_z
        if space is not None:
            return (refer, space)
        return refer
    log_invalid_arg(
        "resolve_orientation_ref",
        "obj",
        obj,
        ["shelf", "shelf_rel", "table", "table_rel", "view", *_DECO_TOKEN_ALL],
    )
    return None


def collect_rel_candidates_with_ref(
    a: str,
    b: str,
    scope_1: list | None,
    scope_2: list | None,
    *,
    env: StudyRoomEnv,
    caller: str,
) -> tuple[list, tuple[np.ndarray, np.ndarray], ShelfSpace | None] | None:
    """Collect relation candidates together with the resolved reference frame.

    Args:
        a: Subject token.
        b: Reference token.
        scope_1: Optional subject scope.
        scope_2: Optional reference scope.
        env: Study-room environment to query.
        caller: Caller name for logging.

    Returns:
        Candidate list with reference axes and optional shelf space, or None when unresolved.
    """
    candidates = collect_rel_candidates(a, b, caller, env, scope_1, scope_2)
    if not candidates:
        return None
    ref = resolve_orientation_ref(env, b, scope_2)
    if ref is None:
        return None
    ref_axes, ref_space = split_ref_with_space(ref)
    return candidates, ref_axes, ref_space
