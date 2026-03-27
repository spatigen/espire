"""Semantic parameter resolvers for task template placeholders."""

import math
import random
import re
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation as R
from espire.app.task.semantic.parsing import (
    GraphLayer,
    Hypo,
    ParamNode,
    SymbolTable,
    sym_param,
)
from espire.app.task.semantic.predicate import AtSpace
from espire.app.task.semantic.shared import (
    _DECORATION_KEYS,
    _DECO_MAPPING_PATTERN,
    _NEAR_FAR_TOKENS,
    _collect_near_far_candidates,
    _filter_same_panel_pairs,
    _get_decoration_with_key_str,
    all_cells,
    books_in_space,
    books_on_table,
    decorations_in_space,
    deco_space_of,
    filter_shelf_near_row_candidates,
    is_near_token,
    split_spaces,
)
from espire.app.task.solver.place import compute_free_space
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.object.decoration import FixedDecoration, RigidDecoration
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.book import get_current_face_normal
from espire.simulation.utils.geometry.spatial_transform import (
    OrientedBBox,
    obb_to_obb,
    point_to_obb,
    to_axes,
)
from espire.utils.logger import get_logger

LOGGER = get_logger(__name__)


def _log_resolver_none(token: str, reason: str):
    """Unified info log when a resolver cannot produce a value."""
    LOGGER.info("[resolver:%s] %s", token, reason)


_LENGTH_UNITS = ("cm", "m")
_SUPERLATIVE_WORDS = frozenset({"closest", "farthest", "furthest", "nearest"})


def _format_length(
    value_m: float,
    *,
    unit: str | None = None,
    cm_precision: int = 1,
    m_precision: int = 2,
) -> str:
    """Format a length in meters with a randomly chosen unit (cm/m)."""
    chosen_unit = unit if unit in _LENGTH_UNITS else random.choice(_LENGTH_UNITS)
    if chosen_unit == "cm":
        value = round(value_m * 100, cm_precision)
        formatted = f"{value:.{cm_precision}f}"
    else:
        value = round(value_m, m_precision)
        formatted = f"{value:.{m_precision}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return f"{formatted}{chosen_unit}"


# ------------------------------------------------------------------------------
# Small utilities
# ------------------------------------------------------------------------------


def apply_placeholder(node: ParamNode, new_key: str, parts: list[str]) -> ParamNode:
    """Apply numbered placeholders (<1>, <2>, …) in ``node.surface_value``.

    Example:
        node.surface_value = ["around <1>", "approximately <1>"]
        apply_placeholder(node, "book_height=0.17", ["0.17"])

    Args:
        node: Template parameter node to rewrite.
        new_key: Concrete key that replaces the symbolic token.
        parts: Placeholder replacement strings.

    Returns:
        Rewritten parameter node with substituted surface strings.
    """
    values = (
        node.surface_value
        if isinstance(node.surface_value, list)
        else [node.surface_value]
    )
    new_values: list[str] = []

    for text in values:
        replaced = text
        placeholders = SymbolTable.PLACEHOLDER_PATTERN.findall(text)
        if placeholders:
            max_index = max(int(i) for i in placeholders)
            if max_index > len(parts):
                raise ValueError(
                    f"Template '{text}' of node '{new_key}' needs {max_index} placeholders but got {len(parts)} parts."
                )

        for i, rep in enumerate(parts, start=1):
            replaced = replaced.replace(f"<{i}>", rep)

        new_values.append(replaced)

    return ParamNode(key=new_key, surface_value=new_values)


def _placeholder_followed_by_superlative(text: str, end_idx: int) -> bool:
    """Return True if the next word after a placeholder is superlative."""
    match = re.match(r"\s+([A-Za-z-]+)", text[end_idx:])
    if not match:
        return False
    word = match.group(1).lower()
    return word.endswith("most") or word in _SUPERLATIVE_WORDS


def apply_rank_shelf_placeholder(
    node: ParamNode, new_key: str, rank: int
) -> ParamNode:
    """Apply ``<1>`` placeholder for rank-shelf templates.

    Args:
        node: Template parameter node to rewrite.
        new_key: Concrete key that replaces the symbolic token.
        rank: Selected rank value.

    Returns:
        Rewritten parameter node with rank-aware surface strings.
    """
    values = (
        node.surface_value
        if isinstance(node.surface_value, list)
        else [node.surface_value]
    )
    new_values: list[str] = []
    ordinal = _ordinal(rank)
    numeric = str(rank)

    for text in values:
        placeholders = SymbolTable.PLACEHOLDER_PATTERN.findall(text)
        if placeholders:
            max_index = max(int(i) for i in placeholders)
            if max_index > 1:
                raise ValueError(
                    f"Template '{text}' of node '{new_key}' needs {max_index} placeholders but got 1 part."
                )

        def _replace(match: re.Match[str]) -> str:
            if match.group(1) != "1":
                raise ValueError(
                    f"Template '{text}' of node '{new_key}' has unexpected placeholder <{match.group(1)}>."
                )
            if _placeholder_followed_by_superlative(text, match.end()):
                return ordinal
            return numeric

        replaced = SymbolTable.PLACEHOLDER_PATTERN.sub(_replace, text)
        new_values.append(replaced)

    return ParamNode(key=new_key, surface_value=new_values)


def _angle_deg(a, b) -> float:
    """Angle between two vectors in degrees (safe for zero-length inputs)."""
    na = np.linalg.norm(np.asarray(a))
    nb = np.linalg.norm(np.asarray(b))
    if na <= 0 or nb <= 0:
        return 0.0
    cos = np.dot(a, b) / (na * nb)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def get_book_tilt_angle(book: Book) -> float:
    """Compute the tilt angle of a book.

    Args:
        book: Book object to evaluate.

    Returns:
        Angle in degrees between the top-edge normal and world +Z.
    """
    normal = get_current_face_normal(book, BookFace.TOP_EDGE)
    return _angle_deg(normal, (0.0, 0.0, 1.0))


_SIZE_RANGE_RADIUS = 0.025
_TILT_ANGLE_TOLERANCE = 5.0
_TILT_ANGLE_MIN = 10.0
_TILT_ANGLE_MAX = 80.0
_PLACEABLE_MIN_RATIO = 0.33
_PLACEABLE_MIN_DIM = 0.1


def is_placeable_space(
    env: StudyRoomEnv,
    space: ShelfSpace,
    *,
    books: list[UsdObject] | None = None,
    decos: list[UsdObject] | None = None,
    min_ratio: float = _PLACEABLE_MIN_RATIO,
    min_dim: float = _PLACEABLE_MIN_DIM,
) -> tuple[bool, OrientedBBox | None, float]:
    """Check whether a shelf space still has usable placement room.

    Args:
        env: Study-room environment used for occupancy queries.
        space: Shelf space to evaluate.
        books: Optional books already occupying the space.
        decos: Optional decorations already occupying the space.
        min_ratio: Minimum usable-volume ratio.
        min_dim: Minimum free dimension in meters.

    Returns:
        Tuple of placeable flag, free-space OBB, and usable-volume ratio.
    """
    if books is None:
        books = books_in_space(env, space)
    if decos is None:
        decos = decorations_in_space(env, space)
    if space.cell_type == "virtual" and (books or decos):
        return False, None, 0.0

    obb, ratio = compute_free_space(env, space, books, decos)
    if obb is None:
        return False, None, ratio

    # OrientedBBox stores half-extents; compare full edge length to 5cm.
    min_extent = min(float(v) for v in obb.half_extent) * 2
    if ratio < min_ratio or min_extent < min_dim:
        return False, obb, ratio
    return True, obb, ratio


def _filter_placeable_spaces(
    env: StudyRoomEnv, spaces: list[ShelfSpace]
) -> list[ShelfSpace]:
    """Restrict space candidates to those that pass placeable checks."""
    if not spaces:
        return []
    result = []
    for s in spaces:
        ok, _, _ = is_placeable_space(env, s)
        if ok:
            result.append(s)
    return result


@sym_param("book_height")
def resolve_book_height(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Choose a height value that partitions table books into two sets."""
    books = books_on_table()
    heights = [book.height for book in books]
    if not heights:
        _log_resolver_none(node.key, "No books on table")
        return None

    candidates: list[float] = []
    for h in heights:
        for delta in (-_SIZE_RANGE_RADIUS * 0.8, 0.0, _SIZE_RANGE_RADIUS * 0.8):
            cand = round(h + delta, 3)
            if cand > 0:
                candidates.append(cand)
    random.shuffle(candidates)

    chosen: float | None = None
    for c in candidates:
        inside = [abs(h - c) <= _SIZE_RANGE_RADIUS for h in heights]
        if any(inside) and not all(inside):
            chosen = c
            break

    if chosen is None:
        _log_resolver_none(
            node.key,
            f"Cannot find a size that splits books (n={len(heights)}, range={max(heights) - min(heights):.3f})",
        )
        return None

    value_m = round(chosen, 2)

    new_key = f"{node.key}={value_m}"
    parts = [_format_length(value_m, cm_precision=1, m_precision=2)]
    return apply_placeholder(node, new_key, parts)


@sym_param("tilt_angle")
def resolve_tilt_angle(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Generate a tilt angle token that separates books by inclination."""
    books = books_on_table(env=env)
    if not books:
        _log_resolver_none(node.key, "No books on table")
        return None

    angles = [get_book_tilt_angle(b) for b in books]
    angles = [a for a in angles if _TILT_ANGLE_MIN <= a <= _TILT_ANGLE_MAX]
    if not angles:
        _log_resolver_none(
            node.key,
            f"No tilt angles within [{_TILT_ANGLE_MIN:.0f}, {_TILT_ANGLE_MAX:.0f}] degrees of +Z",
        )
        return None

    candidates: list[float] = []
    for a in angles:
        for delta in (
            -_TILT_ANGLE_TOLERANCE * 0.8,
            0.0,
            _TILT_ANGLE_TOLERANCE * 0.8,
        ):
            cand = round(a + delta, 1)
            cand = min(_TILT_ANGLE_MAX, max(_TILT_ANGLE_MIN, cand))
            candidates.append(cand)
    random.shuffle(candidates)

    chosen: float | None = None
    for c in candidates:
        inside = [abs(a - c) <= _TILT_ANGLE_TOLERANCE for a in angles]
        if any(inside) and not all(inside):
            chosen = c
            break

    if chosen is None:
        span = max(angles) - min(angles) if angles else 0.0
        _log_resolver_none(
            node.key,
            f"Cannot find a tilt angle that splits books (n={len(angles)}, span={span:.2f})",
        )
        return None

    chosen = round(chosen, 1)
    new_key = f"{node.key}={chosen}"
    return apply_placeholder(node, new_key, [f"{chosen:.1f}"])


@sym_param("place_angle")
def resolve_place_angle(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Sample a feasible placement tilt angle (in degrees)."""
    chosen = round(
        random.uniform(_TILT_ANGLE_MIN, _TILT_ANGLE_MAX),
        1,
    )
    new_key = f"{node.key}={chosen}"
    return apply_placeholder(node, new_key, [f"{chosen:.1f}"])


@sym_param("book_width")
def resolve_book_width(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Choose a width value that partitions table books into two sets."""
    books = books_on_table()
    widths = [book.width for book in books]
    if not widths:
        _log_resolver_none(node.key, "No books on table")
        return None

    candidates: list[float] = []
    for w in widths:
        for delta in (-_SIZE_RANGE_RADIUS * 0.8, 0.0, _SIZE_RANGE_RADIUS * 0.8):
            cand = round(w + delta, 3)
            if cand > 0:
                candidates.append(cand)
    random.shuffle(candidates)

    chosen: float | None = None
    for c in candidates:
        inside = [abs(w - c) <= _SIZE_RANGE_RADIUS for w in widths]
        if any(inside) and not all(inside):
            chosen = c
            break

    if chosen is None:
        _log_resolver_none(
            node.key,
            f"Cannot find a size that splits books (n={len(widths)}, range={max(widths) - min(widths):.3f})",
        )
        return None

    value_m = round(chosen, 2)

    new_key = f"{node.key}={value_m}"
    parts = [_format_length(value_m, cm_precision=1, m_precision=2)]
    return apply_placeholder(node, new_key, parts)


def _normalize_surface_values(values: list | str) -> list:
    """Ensure surface values are a list for uniform label selection."""
    return values if isinstance(values, list) else [values]


def _pick_deco_label(
    obj: RigidDecoration | FixedDecoration,
    values: list,
) -> str | None:
    """Choose a decoration label from the template whitelist intersection."""
    labels = [str(t) for t in getattr(obj, "tags", []) if t]
    if not labels:
        return None
    label_map = {
        label.lower(): label for label in labels if label
    }
    intersection = [
        label_map.get(str(v).lower())
        for v in values
        if isinstance(v, str) and label_map.get(str(v).lower())
    ]
    if not intersection:
        return None
    return random.choice(intersection)


def _decoration_label(obj: RigidDecoration | FixedDecoration) -> str:
    """Human-readable label for a decoration; fall back to name when tags missing."""
    tags = getattr(obj, "tags", None) or []
    for t in tags:
        if t:
            return str(t)
    return getattr(obj, "name", "")


def _get_decorations_with_key(
    env: StudyRoomEnv | None, key: str
) -> list[RigidDecoration | FixedDecoration] | None:
    """Resolve a decoration token to available decorations, or None if missing."""
    if key in _NEAR_FAR_TOKENS:
        candidates = _collect_near_far_candidates(env, key)
    else:
        candidates = []

    if len(candidates) == 0:
        return None
    return candidates

def _make_decoration_setter(param_key: str) -> Callable:
    """Create a symbolic resolver for any pick/place key."""

    def _setter(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
        """Pick a decoration matching the token and attach its tags."""
        obj = _get_decorations_with_key(env, param_key)
        if obj is None:
            _log_resolver_none(node.key, f"No decoration found for {param_key}")
            return None
        if isinstance(obj, list):
            obj = random.choice(obj)
        new_key = f"{node.key}={obj.name}"
        new_value = [v for v in set(node.surface_value) & set(obj.tags)]
        return ParamNode(new_key, new_value)

    _setter.__name__ = f"resolve_{param_key}"
    return _setter


# ---------------------------------------------------------------------
# Batch registration
# ---------------------------------------------------------------------

for k in _DECORATION_KEYS:
    fn = _make_decoration_setter(k)
    sym_param(k)(fn)  # equivalent to @sym_param("xxx")
    globals()[fn.__name__] = fn  # expose for debugging / inspection


def _make_near_far_setter(param_key: str) -> Callable:
    """Create a resolver for table or shelf near/distant tokens."""

    def _setter(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
        """Select one decoration matching the near/far token."""
        candidates = _collect_near_far_candidates(env, param_key)
        if not candidates:
            _log_resolver_none(node.key, f"No candidate decorations for {param_key}")
            return None
        obj = random.choice(candidates)
        new_key = f"{node.key}={obj.name}"
        values = _normalize_surface_values(node.surface_value)
        chosen_label = _pick_deco_label(obj, values)
        if not chosen_label:
            tags = [str(t) for t in getattr(obj, "tags", []) if t]
            _log_resolver_none(
                node.key,
                "No whitelist match for %s; obj=%s tags=%s values=%s"
                % (param_key, obj.name, tags, values),
            )
            return None

        has_placeholder = any(
            SymbolTable.PLACEHOLDER_PATTERN.search(str(v)) for v in values
        )
        if has_placeholder:
            return apply_placeholder(node, new_key, [chosen_label])

        return ParamNode(new_key, [chosen_label])

    _setter.__name__ = f"resolve_{param_key}"
    return _setter


def _make_near_far_pair_setter(param_key: str) -> Callable:
    """Create a resolver for near/far pair tokens."""

    def _setter(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
        """Select two distinct decorations for a pair token."""
        candidates = _collect_near_far_candidates(env, param_key)
        values = _normalize_surface_values(node.surface_value)
        filtered = []
        for obj in {o.name: o for o in candidates}.values():
            label = _pick_deco_label(obj, values)
            if label:
                filtered.append((obj, label))

        if len(filtered) < 2:
            _log_resolver_none(
                node.key, f"Fewer than 2 whitelist-matched decorations for {param_key}"
            )
            return None

        chosen = random.sample(filtered, 2)
        names = [c.name for c, _ in chosen]
        labels = [label for _, label in chosen]
        new_key = f"{node.key}={','.join(names)}"
        # Prefer human-readable labels in surface text; fall back to joined labels when
        # the template does not include placeholders.
        label_parts = [f"the {label}" for label in labels]
        resolved = apply_placeholder(node, new_key, label_parts)
        if resolved.surface_value == node.surface_value:
            resolved = ParamNode(
                new_key, [f"{label_parts[0]} and {label_parts[1]}"]
            )
        return resolved

    _setter.__name__ = f"resolve_{param_key}"
    return _setter


for k in _NEAR_FAR_TOKENS:
    if k.endswith("_pair"):
        fn = _make_near_far_pair_setter(k)
    else:
        fn = _make_near_far_setter(k)
    sym_param(k)(fn)
    globals()[fn.__name__] = fn


def with_distance_to(
    objs: list[Book | ShelfSpace], ref: OrientedBBox | np.ndarray
) -> list[tuple[Book | ShelfSpace, float]]:
    """Compute distances from objects to a reference geometry.

    Args:
        objs: Objects whose OBB distance should be measured.
        ref: Reference OBB or reference point.

    Returns:
        Object-distance pairs for each input object.
    """
    if isinstance(ref, np.ndarray):

        def get_dist(o):
            """Distance from object's OBB to a reference point."""
            obb = o.get_obb()
            _, dist = point_to_obb(obb, ref)
            return dist

    elif isinstance(ref, OrientedBBox):

        def get_dist(o):
            """Distance between object OBB and reference OBB."""
            obb = o.get_obb()
            _, dist = obb_to_obb(obb, ref)
            return dist

    result = [(o, get_dist(o)) for o in objs]
    return result


def _resolve_deco_ref_info(
    env: StudyRoomEnv, obj: str
) -> tuple[RigidDecoration | FixedDecoration | None, ShelfSpace | None, bool, bool]:
    """Resolve decoration reference metadata from a rel-with object token.

    Returns a 4-tuple:
      - deco_obj: resolved decoration instance, or None if not found
      - deco_space: shelf space that contains the decoration, if any
      - is_shelf_near: True when token is a shelf_near variant
      - is_deco_ref: True when the token matched the decoration pattern
    """
    if not isinstance(obj, str):
        return None, None, False, False
    match = _DECO_MAPPING_PATTERN.match(obj)
    if not match:
        return None, None, False, False
    deco_obj = _get_decoration_with_key_str(env, obj)
    if deco_obj is None:
        return None, None, False, True
    deco_space = deco_space_of(env, deco_obj)
    is_shelf_near = match.group(1).startswith("shelf_near")
    return deco_obj, deco_space, is_shelf_near, True


def _exclude_ref_decoration_spaces(
    spaces: list[ShelfSpace],
    deco_obj: RigidDecoration | FixedDecoration | None,
) -> list[ShelfSpace]:
    """Drop spaces that contain the reference decoration (rigid only)."""
    if not spaces or not isinstance(deco_obj, RigidDecoration):
        return spaces
    return [s for s in spaces if not AtSpace.check_position_constraint(deco_obj, s)]


def _collect_rel_with_subjects(
    subj_symbol: str,
    obj: str,
    env: StudyRoomEnv,
) -> list[Book | ShelfSpace] | None:
    """Collect RelWith subject candidates based on symbol and reference token.

    For "space", the split type follows the reference object:
      - view -> split_type="view"
      - shelf/shelf_rel -> split_type="middle"
      - otherwise -> split_type="direct"
    """
    if subj_symbol == "book":
        return books_on_table(env=env)
    if subj_symbol == "space":
        if obj == "view":
            return split_spaces(env, split_type="view")
        if obj in ("shelf", "shelf_rel"):
            return split_spaces(env, split_type="middle")
        return split_spaces(env, split_type="direct")
    if subj_symbol == "cell":
        return all_cells(env)
    return None


def _resolve_distance_reference(
    env: StudyRoomEnv,
    obj: str,
    deco_obj: RigidDecoration | FixedDecoration | None,
    deco_space: ShelfSpace | None,
    *,
    use_cell_for_near: bool = True,
    is_near: bool = False,
):
    """Resolve distance reference geometry to match filter semantics.

    - shelf/table -> use their OBB
    - view -> camera world position
    - decoration -> use containing cell OBB when in a cell, otherwise its center;
      for near tokens, allow using the decoration center instead of the cell OBB
      when use_cell_for_near is False
      for FixedDecoration, raise Z to size_z to match filter behavior
    - absolute -> world origin
    """
    if obj in ("shelf", "shelf_rel"):
        return env.shelf.get_obb()
    if obj in ("table", "table_rel"):
        return env.table.get_obb()
    if obj == "view":
        cam_name = env.get_world_view_name()
        return env.camera_manager.get_camera(cam_name).get_world_pose()[0]
    if deco_obj is not None:
        pos = np.array(deco_obj.get_obb().center, copy=True)
        if isinstance(deco_obj, FixedDecoration):
            pos[2] = deco_obj.size_z
        if deco_space is not None and deco_space.cell_type == "cell":
            if is_near and not use_cell_for_near:
                return pos
            return deco_space.get_obb()
        return pos
    if obj == "absolute":
        return np.array([0.0, 0.0, 0.0])
    return None


def _resolve_translation_reference(
    env: StudyRoomEnv,
    obj: str,
    deco_obj: RigidDecoration | FixedDecoration | None,
    cam_origin: np.ndarray,
    cam_rotation: np.ndarray,
):
    """Resolve translation reference axes to match filter semantics.

    - shelf: axis origin is lifted to shelf mid-height
    - shelf_rel/table_rel: use camera rotation with shelf/table origin
    - decoration: directed -> use object axes; undirected -> use center+camera rotation;
      for FixedDecoration, lift Z to size_z
    """
    if obj == "shelf":
        refer = env.shelf.get_axes()
        refer[0][2] = (env.shelf.height + env.shelf.base_height) / 2
        return refer
    if obj == "shelf_rel":
        shelf_origin = np.array(env.shelf.get_world_pose()[0], copy=True)
        shelf_origin[2] = (env.shelf.height + env.shelf.base_height) / 2
        return (shelf_origin, cam_rotation)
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
    if deco_obj is not None:
        if deco_obj.is_directed:
            refer = deco_obj.get_axes()
            if isinstance(deco_obj, FixedDecoration):
                refer[0][2] = deco_obj.size_z
            return refer
        center = np.array(deco_obj.get_obb().center, copy=True)
        if isinstance(deco_obj, FixedDecoration):
            center[2] = deco_obj.size_z
        return (center, cam_rotation)
    if obj == "absolute":
        return (np.array([0.0, 0.0, 0.0]), R.identity().as_matrix())
    return None


def _collect_distances(
    layer: GraphLayer,
    hypo: Hypo,
    env: StudyRoomEnv,
    *,
    use_cell_for_near: bool = True,
):
    """Resolve RelWith subject/object to distance pairs.

    Behavior:
      - Subject list depends on subj_symbol and reference token (via
        _collect_rel_with_subjects), with placeable-space filtering for
        space/cell and exclusion of the reference decoration's occupied space.
      - Reference geometry follows filter semantics:
          * shelf/table -> their OBBs
          * view -> camera world position
          * decoration in a cell -> use the containing cell OBB
          * decoration elsewhere -> use decoration OBB center; for FixedDecoration,
            lift Z to size_z (top surface)
          * absolute -> world origin
    Returns list[(obj, distance_to_ref)] or None on invalid inputs.
    """
    if layer.func_name != "RelWith":
        LOGGER.error(
            "[_collect_distances] Unsupported layer function %s", layer.func_name
        )
        return None

    subj_tk, obj_tk = layer.arg_tokens[:2]
    subj_symbol = hypo.symtable.get_symbol(subj_tk)
    obj = hypo.symtable.get_symbol(obj_tk)
    deco_obj, deco_space, _, is_deco_ref = _resolve_deco_ref_info(env, obj)
    if is_deco_ref and deco_obj is None:
        return None

    subj = _collect_rel_with_subjects(subj_symbol, obj, env)
    if not isinstance(subj, list):
        LOGGER.error("[_collect_distances] subject %s(%s) is not a list", subj_tk, subj)
        return None
    if subj_symbol in ("space", "cell"):
        subj = _filter_placeable_spaces(env, subj)
        subj = _exclude_ref_decoration_spaces(subj, deco_obj)

    is_near = is_near_token(obj) if isinstance(obj, str) else False
    refer = _resolve_distance_reference(
        env,
        obj,
        deco_obj,
        deco_space,
        use_cell_for_near=use_cell_for_near,
        is_near=is_near,
    )
    if refer is None:
        LOGGER.error("[_collect_distances] object %s(%s) is not supported", obj_tk, obj)
        return None

    return with_distance_to(subj, refer)


# ---------------------------------------------------------------------
# Distance selectors
# ---------------------------------------------------------------------


@sym_param("dist_within")
def resolve_dist_within(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Resolve <dist_within> by sampling a distance inside the object span."""
    with_dist = _collect_distances(layer, hypo, env, use_cell_for_near=False)
    if not with_dist:
        _log_resolver_none(node.key, "No distance candidates collected")
        return None

    dists = [d for _, d in with_dist]
    min_d, max_d = min(dists), max(dists)
    step = 0.1

    if max_d - min_d < step * 2:
        _log_resolver_none(node.key, "All objects are of similar distance")
        return None

    lo_bin = math.ceil(min_d * 10)
    hi_bin = math.floor(max_d * 10) - 1
    if lo_bin >= hi_bin:
        _log_resolver_none(
            node.key,
            f"Invalid distance bins lo={lo_bin} hi={hi_bin} for within selector",
        )
        return None

    value = random.uniform(lo_bin * step, hi_bin * step)
    value = round(value, 1)
    formatted = _format_length(value, cm_precision=0, m_precision=1)
    return apply_placeholder(node, f"{node.key}={value:.1f}", [formatted])


@sym_param("dist_over")
def resolve_dist_over(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Resolve <dist_over> by sampling a distance larger than observed minima."""
    with_dist = _collect_distances(layer, hypo, env, use_cell_for_near=False)
    if not with_dist:
        _log_resolver_none(node.key, "No distance candidates collected")
        return None

    dists = [d for _, d in with_dist]
    min_d, max_d = min(dists), max(dists)
    step = 0.1

    if max_d - min_d < step * 2:
        _log_resolver_none(node.key, "All objects are of similar distance")
        return None

    lo_bin = math.ceil(min_d * 10) + 1
    hi_bin = math.floor(max_d * 10)
    if lo_bin >= hi_bin:
        _log_resolver_none(
            node.key,
            f"Invalid distance bins lo={lo_bin} hi={hi_bin} for over selector",
        )
        return None

    value = random.uniform(lo_bin * step, hi_bin * step)
    value = round(value, 1)
    formatted = _format_length(value, cm_precision=0, m_precision=1)
    return apply_placeholder(node, f"{node.key}={value:.1f}", [formatted])


@sym_param("dist_range")
def resolve_dist_range(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Resolve <dist_range> by sampling a plausible [lo, hi] interval."""
    with_dist = _collect_distances(layer, hypo, env, use_cell_for_near=False)
    if not with_dist:
        _log_resolver_none(node.key, "No distance candidates collected")
        return None

    dists = [d for _, d in with_dist]
    n = len(dists)
    if n < 2:
        _log_resolver_none(node.key, "Fewer than 2 objects for range selection")
        return None

    step = 0.1
    scale = 10
    min_d, max_d = min(dists), max(dists)

    if max_d - min_d < step:
        _log_resolver_none(node.key, "All objects within 10 cm, cannot build range")
        return None

    min_bin = math.floor(min_d * scale)
    max_bin = math.ceil(max_d * scale)
    total_bins = max_bin - min_bin

    # Random window width between 1 and half of total span, capped at 50 bins (≈5 m)
    max_width = min(50, max(1, total_bins // 2))
    width = random.randint(1, max_width)

    # Random start inside valid span
    start_bin = random.randint(min_bin, max_bin - width)
    end_bin = start_bin + width

    lo = round(start_bin * step, 1)
    hi = round(end_bin * step, 1)

    # Avoid artificial 0.0 lower bound unless true
    if lo == 0.0 and min_d > 0.05:
        lo = 0.1

    # Ensure hi > lo
    if hi <= lo:
        hi = lo + step

    unit = random.choice(_LENGTH_UNITS)
    lo_str = _format_length(lo, unit=unit, cm_precision=0, m_precision=1)
    hi_str = _format_length(hi, unit=unit, cm_precision=0, m_precision=1)

    return apply_placeholder(node, f"{node.key}=({lo:.1f},{hi:.1f})", [lo_str, hi_str])


@sym_param("dist_equal")
def resolve_dist_equal(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Pick an existing distance as the target value (≈current dist_* logic)."""
    with_dist = _collect_distances(layer, hypo, env, use_cell_for_near=False)
    if not with_dist:
        _log_resolver_none(node.key, "No distance candidates collected")
        return None

    dists = [d for _, d in with_dist]
    if not dists:
        _log_resolver_none(node.key, "Collected distance list is empty")
        return None
    value = random.choice(dists)
    value = round(value, 1)
    formatted = _format_length(value, cm_precision=0, m_precision=1)
    return apply_placeholder(node, f"{node.key}={value:.1f}", [formatted])


def with_translation_in(
    objs: list[Book | ShelfSpace],
    ref: tuple[np.ndarray, np.ndarray],  # (pos_ref, R_ref)
) -> list[tuple[Book | ShelfSpace, np.ndarray]]:
    """Project object translations into a reference coordinate frame.

    Args:
        objs: Objects whose positions should be projected.
        ref: Reference origin and rotation matrix.

    Returns:
        Object-translation pairs in the reference frame.
    """
    pos_ref, R_ref = ref

    result = []
    for o in objs:
        pos_o, _ = o.get_world_pose()
        local_t, _ = to_axes(pos_o, axes_origin=pos_ref, axes_rotation=R_ref)
        result.append((o, local_t))

    return result


def _collect_translations(layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Resolve RelWith subject/object to translation pairs and ref metadata.

    Behavior:
      - Subject list follows _collect_rel_with_subjects, with placeable-space
        filtering and exclusion of the reference decoration's occupied space.
      - Reference axes follow filter semantics:
          * shelf: use shelf axes with origin lifted to shelf mid-height
          * shelf_rel/table_rel: use shelf/table origin with camera rotation
          * view: camera axes
          * decoration directed: use object axes; for FixedDecoration, lift Z to size_z
          * decoration undirected: use center + camera rotation; for FixedDecoration,
            lift Z to size_z
          * absolute: world origin + identity rotation
    Returns (pairs, ref_space, is_shelf_near, ref_axes), where ref_space is the shelf
    space containing the ref decoration (if any) and is_shelf_near flags shelf_near
    tokens.
    """
    if layer.func_name != "RelWith":
        LOGGER.error(
            "[_collect_translations] Unsupported layer function %s", layer.func_name
        )
        return None

    subj_tk, obj_tk = layer.arg_tokens[:2]
    subj_symbol = hypo.symtable.get_symbol(subj_tk)
    obj = hypo.symtable.get_symbol(obj_tk)
    deco_obj, deco_space, is_shelf_near, is_deco_ref = _resolve_deco_ref_info(env, obj)
    if is_deco_ref and deco_obj is None:
        return None

    subj = _collect_rel_with_subjects(subj_symbol, obj, env)
    if not isinstance(subj, list):
        LOGGER.error(
            "[_collect_translations] subject %s(%s) is not a list", subj_tk, subj
        )
        return None
    if subj_symbol in ("space", "cell"):
        subj = _filter_placeable_spaces(env, subj)
        subj = _exclude_ref_decoration_spaces(subj, deco_obj)

    cam_name = env.get_world_view_name()
    cam_origin, cam_rotation = env.camera_manager.get_camera_axes(cam_name)

    refer = _resolve_translation_reference(
        env, obj, deco_obj, cam_origin, cam_rotation
    )
    if refer is None:
        LOGGER.error(
            "[_collect_translations] object %s(%s) is not supported", obj_tk, obj
        )
        return None

    return with_translation_in(subj, refer), deco_space, is_shelf_near, refer


def _filter_shelf_near_row_pairs(
    pairs: list[tuple[Book | ShelfSpace, np.ndarray]],
    ref_space: ShelfSpace | None,
    *,
    axis: int,
) -> list[tuple[Book | ShelfSpace, np.ndarray]]:
    """Filter translation pairs to match shelf_near row semantics."""
    if not pairs or ref_space is None:
        return pairs
    allowed = set(
        filter_shelf_near_row_candidates([obj for obj, _ in pairs], ref_space, axis=axis)
    )
    return [(obj, loc) for obj, loc in pairs if obj in allowed]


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
    values = {obj: loc[axis] for obj, loc in pairs}
    min_val = values.get(min_space, 0.0)
    max_val = values.get(max_space, 0.0)
    if max_val == min_val:
        return True
    return max_val > min_val


def _shelf_index_order(
    env: StudyRoomEnv,
    ref_axes: tuple[np.ndarray, np.ndarray],
    *,
    axis: int,
    sign: str,
) -> list[int]:
    if axis == 1:
        count = env.shelf.num_cols
    else:
        count = env.shelf.num_rows
    if count <= 0:
        return []
    positive_is_max = _axis_positive_is_max_index(env, ref_axes, axis)
    from_max = positive_is_max if sign == "+" else not positive_is_max
    indices = list(range(count))
    return list(reversed(indices)) if from_max else indices


def _available_shelf_indices(
    objs: list[Book | ShelfSpace],
    *,
    axis: int,
) -> set[int]:
    available: set[int] = set()
    for obj in objs:
        if not isinstance(obj, ShelfSpace):
            continue
        if axis == 1:
            available.update(range(obj.col_idx[0], obj.col_idx[1] + 1))
        else:
            available.update(range(obj.row_idx[0], obj.row_idx[1] + 1))
    return available


@sym_param("oclock")
def resolve_oclock(
    node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv
) -> ParamNode | None:
    """
    Resolve <oclock> by deriving a meaningful clock direction from data.

    A valid clock direction must satisfy:
    - At least one object lies in this direction
    - Not all objects lie in this direction (i.e., it is discriminative)

    This function is intended for question generation, not perception querying.
    """
    # Collect object translations in the reference frame
    trans_info = _collect_translations(layer, hypo, env)
    if not trans_info:
        _log_resolver_none(node.key, "No translation candidates collected for oclock")
        return None
    with_trans, ref_space, is_shelf_near, _ = trans_info
    if not with_trans:
        _log_resolver_none(node.key, "No translation candidates collected for oclock")
        return None
    if is_shelf_near and ref_space is not None:
        with_trans = _filter_shelf_near_row_pairs(with_trans, ref_space, axis=1)
        if not with_trans:
            _log_resolver_none(
                node.key, "No translation candidates after row filter for oclock"
            )
            return None
        with_trans = _filter_same_panel_pairs(with_trans, ref_space)
        if not with_trans:
            _log_resolver_none(
                node.key, "No translation candidates after panel filter for oclock"
            )
            return None

    # Compute yaw angles (in degrees) for each object
    yaw_angles: list[tuple[Book | ShelfSpace, float]] = []
    for o, t in with_trans:
        x, y = t[0], t[1]
        if abs(x) < 1e-3 and abs(y) < 1e-3:
            continue
        angle = math.degrees(
            math.atan2(-y, x)
        )  # clockwise from +X in FLU (x=front, y=left)
        if angle < 0:
            angle += 360
        yaw_angles.append((o, angle))

    # Need at least two objects to form a discriminative question
    if len(yaw_angles) < 2:
        _log_resolver_none(node.key, "Not enough valid objects for oclock selection")
        return None

    # ------------------------------------------------------------
    # Core logic:
    # 1. Map object angles into 12 clock bins (30° each)
    # 2. Select bins that contain some but not all objects
    # 3. Randomly choose one such bin as the question direction
    # ------------------------------------------------------------
    from collections import defaultdict

    def angle_to_clock(a: float) -> int:
        """
        Convert yaw angle to clock number.

        0°   -> 12 o'clock
        30°  -> 1 o'clock
        ...
        330° -> 11 o'clock
        """
        clock = int(((a + 15) % 360) // 30) + 1
        return 12 if clock == 13 else clock

    # Group objects by clock bin
    bins: dict[int, list[Book | ShelfSpace]] = defaultdict(list)
    for o, a in yaw_angles:
        bins[angle_to_clock(a)].append(o)

    total = len(yaw_angles)

    # Keep only discriminative directions
    valid_bins = {clock: objs for clock, objs in bins.items() if 0 < len(objs) < total}

    if not valid_bins:
        _log_resolver_none(
            node.key,
            f"No discriminative oclock | yaw_angles={[round(a, 2) for _, a in yaw_angles]} | bins={{k:len(v) for k,v in bins.items()}}",
        )
        return None

    # Randomly select a meaningful clock direction
    clock_num = random.choice(list(valid_bins.keys()))
    clock_str = str(clock_num)

    new_key = f"{node.key}={clock_str}"
    parts = [clock_str]
    return apply_placeholder(node, new_key, parts)


def _ordinal(n: int) -> str:
    """Convert integer to an ordinal word; empty for first, words up to fifth."""
    if n == 1:
        return ""
    words = {2: "second", 3: "third", 4: "fourth", 5: "fifth"}
    if n in words:
        return words[n]
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _pick_rank(n: int) -> int | None:
    """Randomly choose a rank between 2 and min(3, n)."""
    # choose rank 2..min(3, n)
    if n < 2:
        return None
    hi = min(n, 3)
    if hi < 2:
        return None
    return random.randint(2, hi)


@sym_param("rank_close")
def resolve_rank_close(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Resolve <rank_close> by sampling a valid rank among distance-sorted objects."""
    with_dist = _collect_distances(layer, hypo, env)
    if not with_dist:
        _log_resolver_none(node.key, "No distance candidates collected for rank_close")
        return None
    n = len(with_dist)
    rank = _pick_rank(n)
    if rank is None:
        _log_resolver_none(node.key, f"Not enough candidates ({n}) for rank_close")
        return None
    new_key = f"{node.key}={rank}"
    return apply_placeholder(node, new_key, [_ordinal(rank)])


@sym_param("rank_far")
def resolve_rank_far(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Resolve <rank_far> by sampling a valid rank among distance-sorted objects."""
    with_dist = _collect_distances(layer, hypo, env)
    if not with_dist:
        _log_resolver_none(node.key, "No distance candidates collected for rank_far")
        return None
    n = len(with_dist)
    rank = _pick_rank(n)
    if rank is None:
        _log_resolver_none(node.key, f"Not enough candidates ({n}) for rank_far")
        return None
    new_key = f"{node.key}={rank}"
    return apply_placeholder(node, new_key, [_ordinal(rank)])


def _rank_orientation_coord(
    node: ParamNode,
    layer: GraphLayer,
    hypo: Hypo,
    env: StudyRoomEnv,
    axis: int,
    reverse: bool,
    token: str,
):
    """Shared implementation for rank-based orientation tokens along an axis."""
    trans_info = _collect_translations(layer, hypo, env)
    if not trans_info:
        _log_resolver_none(node.key, f"No translation candidates collected for {token}")
        return None
    with_trans, ref_space, is_shelf_near, _ = trans_info
    if not with_trans:
        _log_resolver_none(node.key, f"No translation candidates collected for {token}")
        return None
    if is_shelf_near and ref_space is not None:
        with_trans = _filter_shelf_near_row_pairs(with_trans, ref_space, axis=axis)
        if not with_trans:
            _log_resolver_none(
                node.key, f"No translation candidates after row filter for {token}"
            )
            return None
    if is_shelf_near and ref_space is not None and axis in (0, 1):
        with_trans = _filter_same_panel_pairs(with_trans, ref_space)
        if not with_trans:
            _log_resolver_none(
                node.key,
                f"No translation candidates after panel filter for {token}",
            )
            return None
    n = len(with_trans)
    rank = _pick_rank(n)
    if rank is None:
        _log_resolver_none(node.key, f"Not enough candidates ({n}) for {token}")
        return None
    # sort pairs
    with_trans.sort(key=lambda x: x[1][axis], reverse=reverse)
    # ensure rank within bounds
    idx = min(rank - 1, n - 1)
    target_val = with_trans[idx][1][axis]
    eps = 1e-4
    subset = [o for o, loc in with_trans if abs(loc[axis] - target_val) <= eps]
    if not subset:
        _log_resolver_none(node.key, f"No subset found at rank {rank} for {token}")
        return None
    new_key = f"{node.key}={rank}"
    return apply_placeholder(node, new_key, [_ordinal(rank)])


def _rank_orientation_shelf(
    node: ParamNode,
    layer: GraphLayer,
    hypo: Hypo,
    env: StudyRoomEnv,
    axis: int,
    sign: str,
    token: str,
):
    """Shared implementation for shelf row/col rank tokens."""
    trans_info = _collect_translations(layer, hypo, env)
    if not trans_info:
        _log_resolver_none(node.key, f"No translation candidates collected for {token}")
        return None
    with_trans, ref_space, is_shelf_near, ref_axes = trans_info
    if not with_trans:
        _log_resolver_none(node.key, f"No translation candidates collected for {token}")
        return None
    if is_shelf_near and ref_space is not None:
        with_trans = _filter_shelf_near_row_pairs(with_trans, ref_space, axis=axis)
        if not with_trans:
            _log_resolver_none(
                node.key, f"No translation candidates after row filter for {token}"
            )
            return None
    if is_shelf_near and ref_space is not None and axis in (0, 1):
        with_trans = _filter_same_panel_pairs(with_trans, ref_space)
        if not with_trans:
            _log_resolver_none(
                node.key,
                f"No translation candidates after panel filter for {token}",
            )
            return None

    order = _shelf_index_order(env, ref_axes, axis=axis, sign=sign)
    if not order:
        _log_resolver_none(node.key, f"No shelf indices available for {token}")
        return None
    available = _available_shelf_indices([o for o, _ in with_trans], axis=axis)
    available_ranks = [i for i, idx in enumerate(order, start=1) if idx in available]
    if not available_ranks:
        _log_resolver_none(node.key, f"No shelf candidates collected for {token}")
        return None
    rank_pos = _pick_rank(len(available_ranks))
    if rank_pos is None:
        _log_resolver_none(
            node.key, f"Not enough candidates ({len(available_ranks)}) for {token}"
        )
        return None
    rank = available_ranks[rank_pos - 1]
    target_idx = order[rank - 1]

    subset = [
        o
        for o, _ in with_trans
        if isinstance(o, ShelfSpace)
        and (
            o.col_idx[0] <= target_idx <= o.col_idx[1]
            if axis == 1
            else o.row_idx[0] <= target_idx <= o.row_idx[1]
        )
    ]
    if not subset:
        _log_resolver_none(node.key, f"No subset found at rank {rank} for {token}")
        return None
    new_key = f"{node.key}={rank}"
    return apply_rank_shelf_placeholder(node, new_key, rank)


@sym_param("rank_most_y+")
def resolve_rank_most_y_plus(node, layer, hypo, env):
    """Resolve rank_most_y+ by picking the kth item along +Y in view frame."""
    return _rank_orientation_coord(
        node, layer, hypo, env, axis=1, reverse=True, token="rank_most_y+"
    )


@sym_param("rank_most_y-")
def resolve_rank_most_y_minus(node, layer, hypo, env):
    """Resolve rank_most_y- by picking the kth item along -Y in view frame."""
    return _rank_orientation_coord(
        node, layer, hypo, env, axis=1, reverse=False, token="rank_most_y-"
    )


@sym_param("rank_shelf_y+")
def resolve_rank_shelf_y_plus(node, layer, hypo, env):
    """Resolve rank_shelf_y+ along intrinsic shelf +Y."""
    return _rank_orientation_shelf(
        node, layer, hypo, env, axis=1, sign="+", token="rank_shelf_y+"
    )


@sym_param("rank_shelf_y-")
def resolve_rank_shelf_y_minus(node, layer, hypo, env):
    """Resolve rank_shelf_y- along intrinsic shelf -Y."""
    return _rank_orientation_shelf(
        node, layer, hypo, env, axis=1, sign="-", token="rank_shelf_y-"
    )


@sym_param("rank_shelf_y")
def resolve_rank_shelf_y(node, layer, hypo, env):
    """Resolve rank_shelf_y along intrinsic shelf +Y."""
    return _rank_orientation_shelf(
        node, layer, hypo, env, axis=1, sign="+", token="rank_shelf_y"
    )


@sym_param("rank_shelf_z+")
def resolve_rank_shelf_z_plus(node, layer, hypo, env):
    """Resolve rank_shelf_z+ along intrinsic shelf +Z."""
    return _rank_orientation_shelf(
        node, layer, hypo, env, axis=2, sign="+", token="rank_shelf_z+"
    )


@sym_param("rank_shelf_z-")
def resolve_rank_shelf_z_minus(node, layer, hypo, env):
    """Resolve rank_shelf_z- along intrinsic shelf -Z."""
    return _rank_orientation_shelf(
        node, layer, hypo, env, axis=2, sign="-", token="rank_shelf_z-"
    )


@sym_param("rank_shelf_z")
def resolve_rank_shelf_z(node, layer, hypo, env):
    """Resolve rank_shelf_z along intrinsic shelf +Z."""
    return _rank_orientation_shelf(
        node, layer, hypo, env, axis=2, sign="+", token="rank_shelf_z"
    )


@sym_param("count_fewer")
def resolve_count_fewer(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Pick a count threshold where some but not all cells have fewer books."""
    units = _filter_placeable_spaces(env, split_spaces(env))
    count_info: list[tuple[ShelfSpace, int]] = []

    for c in units:
        books = books_in_space(env, c)
        count = len(books)
        if count > 0:
            count_info.append((c, count))

    if not count_info:
        LOGGER.warning("[resolve_count_fewer] No non-empty shelf spaces found")
        _log_resolver_none(node.key, "No non-empty shelf spaces")
        return None

    unique_counts = sorted(set(cnt for _, cnt in count_info))
    if len(unique_counts) <= 1:
        LOGGER.warning(
            "[resolve_count_fewer] All non-empty spaces have same count: %d",
            unique_counts[0],
        )
        _log_resolver_none(node.key, "All non-empty spaces share same count")
        return None

    valid_thresholds = []
    for x in unique_counts[1:]:
        subset = [c for c, cnt in count_info if cnt < x]
        if subset and len(subset) < len(count_info):
            valid_thresholds.append(x)

    if not valid_thresholds:
        LOGGER.warning(
            "[resolve_count_fewer] No valid threshold that produces partial subset"
        )
        _log_resolver_none(node.key, "No valid threshold for partial subset")
        return None

    x = random.choice(valid_thresholds)
    new_key = f"{node.key}={x}"
    parts = [str(x)]
    return apply_placeholder(node, new_key, parts)


@sym_param("count_more")
def resolve_count_more(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Pick a count threshold where some but not all cells have more books."""
    units = _filter_placeable_spaces(env, split_spaces(env))
    count_info: list[tuple[ShelfSpace, int]] = []

    for c in units:
        books = books_in_space(env, c)
        count = len(books)
        if count > 0:
            count_info.append((c, count))

    if not count_info:
        LOGGER.warning("[resolve_count_more] No non-empty shelf spaces found")
        _log_resolver_none(node.key, "No non-empty shelf spaces")
        return None

    unique_counts = sorted(set(cnt for _, cnt in count_info))
    if len(unique_counts) <= 1:
        LOGGER.warning(
            "[resolve_count_more] All non-empty spaces have same count: %d",
            unique_counts[0],
        )
        _log_resolver_none(node.key, "All non-empty spaces share same count")
        return None

    valid_thresholds = []
    for x in unique_counts[:-1]:
        subset = [c for c, cnt in count_info if cnt > x]
        if subset and len(subset) < len(count_info):
            valid_thresholds.append(x)

    if not valid_thresholds:
        LOGGER.warning(
            "[resolve_count_more] No valid threshold that produces partial subset"
        )
        _log_resolver_none(node.key, "No valid threshold for partial subset")
        return None

    x = random.choice(valid_thresholds)
    new_key = f"{node.key}={x}"
    parts = [str(x)]
    return apply_placeholder(node, new_key, parts)


@sym_param("count")
def resolve_count(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Pick an exact book count that only some non-empty cells match."""
    units = _filter_placeable_spaces(env, split_spaces(env))
    count_info: list[tuple[ShelfSpace, int]] = []

    for c in units:
        books = books_in_space(env, c)
        count = len(books)
        if count > 0:
            count_info.append((c, count))

    if not count_info:
        LOGGER.warning("[resolve_count] No non-empty shelf spaces found")
        _log_resolver_none(node.key, "No non-empty shelf spaces")
        return None

    unique_counts = sorted(set(cnt for _, cnt in count_info))
    if len(unique_counts) <= 1:
        LOGGER.warning(
            "[resolve_count] All non-empty spaces have same count: %d", unique_counts[0]
        )
        _log_resolver_none(node.key, "All non-empty spaces share same count")
        return None

    valid_thresholds = []
    for x in unique_counts:
        subset = [c for c, cnt in count_info if cnt == x]
        if subset and len(subset) < len(count_info):
            valid_thresholds.append(x)

    if not valid_thresholds:
        LOGGER.warning("[resolve_count] No valid threshold that produces partial subset")
        _log_resolver_none(node.key, "No valid threshold for partial subset")
        return None

    x = random.choice(valid_thresholds)
    new_key = f"{node.key}={x}"
    parts = [str(x)]
    return apply_placeholder(node, new_key, parts)


@sym_param("space_altitude")
def resolve_space_altitude(
    node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv
):
    """Resolve absolute space height (world Z) from a random space."""
    spaces = _filter_placeable_spaces(env, split_spaces(env))
    if not spaces:
        _log_resolver_none(node.key, "No placeable shelf spaces found")
        return None
    ref = random.choice(spaces)
    height = round(ref.get_world_pose()[0][2], 1)
    new_key = f"{node.key}={height}"
    parts = [_format_length(height, cm_precision=0, m_precision=1)]
    return apply_placeholder(node, new_key, parts)


@sym_param("space_height")
def resolve_space_height(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Resolve a space height token using a random split space."""
    spaces = _filter_placeable_spaces(env, split_spaces(env))
    if not spaces:
        _log_resolver_none(node.key, "No placeable shelf spaces found")
        return None
    ref = random.choice(spaces)
    height = ref.height
    new_key = f"{node.key}={height}"
    parts = [_format_length(height, cm_precision=0, m_precision=2)]
    return apply_placeholder(node, new_key, parts)


@sym_param("space_width")
def resolve_space_width(node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv):
    """Resolve a space width token using a random placeable space."""
    spaces = _filter_placeable_spaces(env, split_spaces(env))
    if not spaces:
        _log_resolver_none(node.key, "No placeable shelf spaces found")
        return None
    ref = random.choice(spaces)
    width = ref.width
    new_key = f"{node.key}={width}"
    parts = [_format_length(width, cm_precision=0, m_precision=2)]
    return apply_placeholder(node, new_key, parts)


@sym_param("space_row_col")
def resolve_space_row_col(
    node: ParamNode, layer: GraphLayer, hypo: Hypo, env: StudyRoomEnv
):
    """Resolve a (row, col) token from a random cell index (1-based)."""
    spaces = _filter_placeable_spaces(env, all_cells(env))
    if not spaces:
        LOGGER.warning("[resolve_space_row_col] No placeable cell spaces found")
        _log_resolver_none(node.key, "No placeable cell spaces found")
        return None
    ref = random.choice(spaces)
    row = ref.row_idx[0]
    col = ref.col_idx[0]
    new_key = f"{node.key}=({row},{col})"
    parts = [str(row + 1), str(col + 1)]
    return apply_placeholder(node, new_key, parts)


def empty_spaces(env: StudyRoomEnv, scope: list[ShelfSpace] | None = None):
    """Collect empty shelf spaces.

    Args:
        env: Study-room environment to query.
        scope: Optional shelf-space scope to filter.

    Returns:
        Shelf spaces containing no books or decorations.
    """
    if scope is not None:
        units = scope
    else:
        units = split_spaces(env)

    result = []
    for c in units:
        if len(books_in_space(env, c)) == 0 and len(decorations_in_space(env, c)) == 0:
            result.append(c)
    return result


def partial_spaces(env: StudyRoomEnv, scope: list[ShelfSpace] | None = None):
    """Collect occupied shelf spaces that still have free volume.

    Args:
        env: Study-room environment to query.
        scope: Optional shelf-space scope to filter.

    Returns:
        Shelf spaces that are occupied but still placeable.
    """
    if scope is not None:
        units = scope
    else:
        units = split_spaces(env)

    result = []
    for c in units:
        books = books_in_space(env, c)
        decos = decorations_in_space(env, c)
        if len(books) == 0 and len(decos) == 0:
            continue
        ok, _, _ = is_placeable_space(env, c, books=books, decos=decos)
        if ok:
            result.append(c)
    return result


def crowded_spaces(env: StudyRoomEnv, scope: list[ShelfSpace] | None = None):
    """Return the most crowded physical cell (book count dominates)."""
    if scope is not None:
        units = scope
    else:
        units = split_spaces(env)

    candidates = []
    for c in units:
        if c.cell_type != "cell":
            continue
        books = books_in_space(env, c)
        decos = decorations_in_space(env, c)
        if len(books) == 0 and len(decos) == 0:
            continue
        ok, obb, ratio = is_placeable_space(env, c, books=books, decos=decos)
        if ok:
            candidates.append((c, obb, ratio))

    if not candidates:
        return []

    # Select the one with the smallest ratio (most crowded)
    candidates.sort(key=lambda x: x[2])
    c_best, obb_best, ratio_best = candidates[0]

    # Re-evaluate content for warning logic
    decos_best = decorations_in_space(env, c_best)

    if len(decos_best) > 0 or ratio_best < _PLACEABLE_MIN_RATIO:
        return []

    return [c_best]
