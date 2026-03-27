"""Shelf placement stage for synthesized scenes."""

import random
from typing import Literal, TypeAlias, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.app.synthesis.config import SceneConfig
from espire.app.synthesis.placement.decoration import SmallDecorationPlacer
from espire.app.synthesis.placement.shelf import ShelfPlacer
from espire.app.synthesis.stage.base import GenerationStage
from espire.app.synthesis.utils import make_book
from espire.simulation.env.core.object import SingleRigidObject
from espire.simulation.env.object.book import Book
from espire.simulation.env.object.shelf import Shelf
from espire.simulation.env.object.space import ShelfSpace
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.asset import AssetLoader
from espire.simulation.utils.geometry.spatial_transform import (
    axes_to_rotation,
    to_axes,
)
from espire.utils.logger import get_logger

ShelfFillChoice: TypeAlias = Literal["one_third", "two_third", "full"]


class ShelfPlacementStage(GenerationStage):
    """Stage that places books and decorations on shelf spaces."""

    STR_ID = "on_shelf@v1"
    LOGGER = get_logger(__qualname__)
    _FIT_R = 0.02

    def __init__(self, config: SceneConfig):
        """Initialize stage options derived from the input config."""
        super().__init__(config)
        raw_cfg = config.raw_config if isinstance(config.raw_config, dict) else {}
        meta_cfg = raw_cfg.get("meta", {}) if isinstance(raw_cfg.get("meta", {}), dict) else {}
        self._force_max_book_thickness = bool(
            raw_cfg.get("force_max_book_thickness", False)
            or meta_cfg.get("force_max_book_thickness", False)
        )

    _CHOICES = ("one_third", "two_third", "full")
    _MAX_BOOKS_PER_PILE = 4
    _MIN_BOOKS_PER_PILE = 2
    _MAX_BOOKS_PER_PILE_VERTICAL_FILL = 20
    _MAX_VERTICAL_FILL_BOOKS_DEFAULT = 30
    _SLOT_DECO_YAW = 30.0
    _MAX_ASSIGNMENT_ATTEMPTS = 10
    _DEFAULT_DECO_COUNT = 2
    _BOOK_PLACE_RETRIES = 8
    # Global compatibility switch for shelf book sizing:
    # False -> keep native asset size (from assets/books/*/info.yml)
    # True  -> randomize size via AssetLoader.generate_book_sizes
    _RANDOMIZE_SHELF_BOOK_SIZE = False
    _EXTRA_BOOK_ATTEMPTS_LIMIT = 50
    _FALLBACK_BOOK_WIDTH = 0.14
    _FALLBACK_BOOK_THICKNESS = 0.025
    _FALLBACK_BOOK_THICKNESS_MIN = 0.005
    _FALLBACK_BOOK_THICKNESS_TABLE = 0.02
    _RESET_BOOK_POSE = [0.0, 0.0, 0.0]
    _MIN_VERTICAL_FILL_THICKNESS = min(AssetLoader.BOOK_THICKNESS["medium"])
    _MIN_VERTICAL_COUNTS = {"one_third": 1, "two_third": 2, "full": 3}
    _MIN_VERTICAL_FILL_COUNTS_CELL = {"one_third": 1, "two_third": 2, "full": 3}
    _MIN_VERTICAL_FILL_COUNTS_MIXED = {"one_third": 0, "two_third": 1, "full": 2}

    def _log_skip(self, reason: str, **extra) -> None:
        suffix = ""
        if extra:
            suffix = " | " + ", ".join(f"{k}={v}" for k, v in extra.items())
        self.LOGGER.warning("shelf_stage_skip: %s%s", reason, suffix)

    @staticmethod
    def _deco_fit_r(deco: SingleRigidObject) -> float:
        return ShelfPlacementStage._FIT_R

    @staticmethod
    def _book_fit_r_from_size(size: dict) -> float:
        return ShelfPlacementStage._FIT_R

    @classmethod
    def _use_random_book_size(cls) -> bool:
        return bool(cls._RANDOMIZE_SHELF_BOOK_SIZE)

    def _get_asset_default_size(self, asset_path: str) -> dict[str, float | str]:
        cached = self._asset_default_size_cache.get(asset_path)
        if cached is not None:
            return dict(cached)

        _, asset_cfg = Book.load_config_from_directory(asset_path)
        book_cfg = asset_cfg.get("Book", {}) if isinstance(asset_cfg, dict) else {}
        size_cfg = book_cfg.get("Size", {}) if isinstance(book_cfg, dict) else {}
        size: dict[str, float | str] = {
            "name": "asset_default",
            "height": float(size_cfg.get("Height", ShelfPlacer._HEIGHT_CAP)),
            "width": float(size_cfg.get("Width", self._FALLBACK_BOOK_WIDTH)),
            "thickness": float(
                size_cfg.get("Thickness", self._FALLBACK_BOOK_THICKNESS)
            ),
        }
        self._asset_default_size_cache[asset_path] = dict(size)
        return size

    def _sample_or_default_book_size(
        self,
        *,
        asset_path: str,
        height_upper: float,
        fallback_name: str,
        fallback_height: float,
        fallback_width: float,
        fallback_thickness: float,
        force_max_thickness: bool,
        min_thickness: float | None = None,
    ) -> dict[str, float | str]:
        if not self._use_random_book_size():
            return self._get_asset_default_size(asset_path)

        sizes = AssetLoader.generate_book_sizes(
            1,
            height_upper=height_upper,
            force_max_thickness=force_max_thickness,
        )
        size: dict[str, float | str] = (
            dict(sizes[0])
            if sizes
            else {
                "name": fallback_name,
                "height": float(fallback_height),
                "width": float(fallback_width),
                "thickness": float(
                    max(fallback_thickness, self._FALLBACK_BOOK_THICKNESS_MIN)
                ),
            }
        )
        if min_thickness is not None:
            size["thickness"] = max(float(size["thickness"]), float(min_thickness))
        return size

    def get_choices(self) -> Sequence[ShelfFillChoice]:
        """Return supported shelf fill choices.

        Returns:
            Sequence of available shelf fill choices.
        """
        return self._CHOICES

    def execute(self, key: ShelfFillChoice) -> SceneConfig | None:
        """Execute one shelf fill choice.

        Args:
            key: Shelf fill choice to execute.

        Returns:
            Updated scene config on success, or None on failure.
        """
        new_config = self.config.copy()

        # global pools and counters
        self._book_assets: list[tuple[str, str]] = AssetLoader.get_book_list()
        self._asset_default_size_cache: dict[str, dict[str, float | str]] = {}
        self._offset: int = self._derive_book_offset(
            new_config.raw_config, new_config.placed_books
        )
        self._name_to_asset: dict[str, tuple[str, str]] = {}

        if key not in self._CHOICES:
            self._log_skip("invalid_choice", choice=key)
            return None

        env = self._set_env()
        result = self._execute_fill(env, key)
        if result is None:
            self._log_skip(
                "execute_fill_none",
                choice=key,
            )
            return None

        placed_meta, deco_meta, tags, allow_empty = result
        if (not placed_meta) and (not deco_meta) and not allow_empty:
            self._log_skip(
                "no_placements",
                choice=key,
                allow_empty=allow_empty,
                placed=len(placed_meta or {}),
                deco=len(deco_meta or {}),
            )
            return None

        # compute remaining pool
        placed_names = set(placed_meta.keys())
        placed_cps = {
            self._name_to_asset[nm]
            for nm in placed_names
            if nm in self._name_to_asset
        }
        available_books = [
            cp for cp in self._book_assets if cp not in placed_cps
        ]  # kept for compatibility

        return self._update_config(
            new_config, key, placed_meta, deco_meta, available_books, tags
        )

    @staticmethod
    def _derive_book_offset(raw_cfg: dict, fallback: int) -> int:
        """Choose the next book index from existing `book_*` keys."""
        books = raw_cfg.get("books", {}) if isinstance(raw_cfg, dict) else {}
        if not isinstance(books, dict):
            return int(fallback or 0)
        max_id = -1
        for key in books.keys():
            if not isinstance(key, str) or not key.startswith("book_"):
                continue
            suffix = key.split("_", 1)[-1]
            if not suffix.isdigit():
                continue
            max_id = max(max_id, int(suffix))
        if max_id >= 0:
            return max_id + 1
        return int(fallback or 0)

    def _execute_fill(
        self, env: StudyRoomEnv, key: ShelfFillChoice
    ) -> tuple[dict, dict, dict, bool] | None:
        shelf = env.shelf
        spaces = list(shelf.cells)
        if not spaces:
            self._log_skip("no_spaces", choice=key)
            return None

        need_decos = self._DEFAULT_DECO_COUNT
        deco_objects = self._sample_decorations() if need_decos > 0 else []

        total_weight = self._total_weight(spaces)
        target_weight = self._calc_target_weight(key, total_weight)
        if target_weight <= 0:
            self._log_skip(
                "zero_target_weight",
                choice=key,
                total_weight=total_weight,
                target_weight=target_weight,
            )
            return None

        placed_meta: dict[str, dict] = {}
        deco_meta: dict[str, dict] = {}

        assignment = None
        for _ in range(self._MAX_ASSIGNMENT_ATTEMPTS):
            assignment = self._build_assignment(
                spaces=spaces,
                target_weight=target_weight,
                need_decos=need_decos,
                choice=key,
                deco_objects=deco_objects,
            )
            if assignment is not None:
                break
        if assignment is None:
            self._log_skip(
                "assignment_failed",
                choice=key,
                total_weight=total_weight,
                target_weight=target_weight,
                need_decos=need_decos,
                spaces=len(spaces),
                retries=self._MAX_ASSIGNMENT_ATTEMPTS,
            )
            return None
        chosen_slots, deco_plan, book_counts, small_pile_slots = assignment

        # pre-sample decorations (directed + non-directed)
        if not (need_decos > 0 and deco_plan):
            deco_objects = []
        deco_records = []
        deco_by_space: dict[ShelfSpace, list[dict]] = {}
        for idx, (is_directed, slot) in enumerate(deco_plan):
            rec = {
                "obj_idx": idx,
                "is_directed": is_directed,
                "slot": slot,
                "name_idx": idx + 1,
            }
            deco_records.append(rec)
            deco_by_space.setdefault(slot, []).append(rec)

        slot_modes: dict[ShelfSpace, str] = {}

        # place per-space; panels combine multiple positions in one call
        for slot in chosen_slots:
            slot_decos = deco_by_space.get(slot, [])
            book_count = book_counts.get(slot, 0)

            if slot.cell_type == "cell":
                for deco_info in slot_decos:
                    succ = self._try_place_decoration(
                        env,
                        slot,
                        deco_objects,
                        deco_info["obj_idx"],
                        deco_info["is_directed"],
                    )
                    if not succ:
                        self._log_skip(
                            "place_deco_failed",
                            choice=key,
                            slot_type=slot.cell_type,
                            deco_idx=deco_info["obj_idx"],
                        )
                        return None
                    deco_meta.update(
                        self._rename_deco_meta(
                            self._meta_world_to_relative(shelf, succ),
                            deco_info["name_idx"],
                        )
                    )

                if book_count > 0:
                    succ_books = self._try_place_books(
                        env,
                        slot,
                        pile_count_override=1,
                        min_pile_count=1,
                        mode_tracker=slot_modes,
                        small_pile=slot in small_pile_slots,
                    )
                    if succ_books is None:
                        self._log_skip(
                            "place_books_failed",
                            choice=key,
                            slot_type=slot.cell_type,
                            pile_count=1,
                        )
                        return None
                    placed_meta.update(
                        self._meta_world_to_relative(shelf, succ_books)
                    )
                continue

            # panel handling
            if (book_count <= 0) and (not slot_decos):
                continue

            result = self._try_place_books(
                env,
                slot,
                pile_count_override=book_count,
                deco_infos=slot_decos if slot_decos else None,
                deco_objects=deco_objects if slot_decos else None,
                min_pile_count=book_count if book_count > 0 else 0,
                small_pile=slot in small_pile_slots,
            )

            if result is None:
                self._log_skip(
                    "place_books_failed",
                    choice=key,
                    slot_type=slot.cell_type,
                    pile_count=book_count,
                )
                return None

            if isinstance(result, tuple):
                succ_books, succ_deco = result
            else:
                succ_books, succ_deco = result, {}

            if succ_books:
                placed_meta.update(
                    self._meta_world_to_relative(shelf, succ_books)
                )
            if succ_deco:
                if not slot_decos:
                    self._log_skip(
                        "panel_deco_missing_meta",
                        choice=key,
                        slot_type=slot.cell_type,
                    )
                    return None
                succ_items = list(succ_deco.items())
                if len(succ_items) < len(slot_decos):
                    self._log_skip(
                        "panel_deco_missing_meta",
                        choice=key,
                        slot_type=slot.cell_type,
                    )
                    return None
                for rec, (k, v) in zip(slot_decos, succ_items):
                    deco_meta.update(
                        self._rename_deco_meta(
                            self._meta_world_to_relative(
                                shelf, {k: v}
                            ),
                            rec["name_idx"],
                        )
                    )
            if slot_decos and not succ_deco:
                self._log_skip(
                    "panel_deco_missing_meta",
                    choice=key,
                    slot_type=slot.cell_type,
                )
                return None

        tags = self._build_tags(
            spaces=spaces,
            choice=key,
            chosen_slots=chosen_slots,
            deco_plan=deco_plan,
        )
        if not self._check_vertical_requirements(
            choice=key,
            spaces=spaces,
            chosen_slots=chosen_slots,
            book_counts=book_counts,
            slot_modes=slot_modes,
        ):
            return None
        if (not placed_meta) and (not deco_meta):
            self._log_skip(
                "empty_after_placement",
                choice=key,
                chosen_slots=len(chosen_slots),
                deco_plan=len(deco_plan),
                book_positions=len(book_counts),
            )
            return None
        return placed_meta, deco_meta, tags, False

    def _update_config(
        self,
        config: SceneConfig,
        choice: str,
        placed_books: dict,
        deco_meta: dict,
        available_books: list,
        tags: dict,
    ) -> SceneConfig:
        config.stage_info[self.__class__.__name__] = choice

        existing_books = config.raw_config.get("books", {})
        if not isinstance(existing_books, dict):
            existing_books = {}
        existing_books.update(placed_books or {})
        config.raw_config["books"] = existing_books

        if deco_meta:
            existing_deco = config.raw_config.get("decorations", {})
            if not isinstance(existing_deco, dict):
                existing_deco = {}
            for k, v in deco_meta.items():
                if k in existing_deco:
                    prev = existing_deco[k]
                    if isinstance(prev, list):
                        prev.append(v)
                    else:
                        existing_deco[k] = [prev, v]
                else:
                    existing_deco[k] = v
            config.raw_config["decorations"] = existing_deco

        if tags:
            meta = config.raw_config.get("meta", {})
            if not isinstance(meta, dict):
                meta = {}
            meta["tags"] = tags
            config.raw_config["meta"] = meta

        config.available_book_list = available_books
        current_cnt = config.placed_books or 0
        config.placed_books = current_cnt + len(placed_books or {})
        return config

    def _build_tags(
        self,
        *,
        spaces: list[ShelfSpace],
        choice: str,
        chosen_slots: list[ShelfSpace],
        deco_plan: list[tuple[bool, ShelfSpace]],
    ) -> dict[str, bool]:
        total_slots = len(spaces)
        cell_slots = [sp for sp in spaces if sp.cell_type == "cell"]
        panel_slots = [sp for sp in spaces if sp.cell_type == "panel"]

        used_cell_slots = {sp for sp in chosen_slots if sp.cell_type == "cell"}
        deco_slots = [slot for _, slot in deco_plan]

        only_slot = bool(cell_slots) and len(cell_slots) == total_slots
        only_panel = bool(panel_slots) and len(panel_slots) == total_slots
        has_slot = bool(cell_slots)
        has_empty = any(sp not in used_cell_slots for sp in cell_slots)
        slot_full = choice == "full" and len(chosen_slots) >= total_slots

        pair_on_panel = False
        if len(deco_slots) >= 2:
            panel_decos = [sp for sp in deco_slots if sp.cell_type == "panel"]
            pair_on_panel = len(panel_decos) >= 2 and len(set(panel_decos)) == 1

        return {
            "only_slot": only_slot,
            "has_slot": has_slot,
            "only_panel": only_panel,
            "has_empty": has_empty,
            "slot_full": slot_full,
            "pair_on_panel": pair_on_panel,
        }

    def _check_vertical_requirements(
        self,
        *,
        choice: str,
        spaces: list[ShelfSpace],
        chosen_slots: list[ShelfSpace],
        book_counts: dict[ShelfSpace, int],
        slot_modes: dict[ShelfSpace, str],
    ) -> bool:
        cell_spaces = [sp for sp in spaces if sp.cell_type == "cell"]
        if not cell_spaces:
            return True

        has_panel = any(sp.cell_type == "panel" for sp in spaces)
        min_vertical = self._MIN_VERTICAL_COUNTS.get(choice, 0)
        if has_panel:
            min_fill = self._MIN_VERTICAL_FILL_COUNTS_MIXED.get(choice, 0)
        else:
            min_fill = self._MIN_VERTICAL_FILL_COUNTS_CELL.get(choice, 0)

        candidates = [
            sp
            for sp in chosen_slots
            if sp.cell_type == "cell" and book_counts.get(sp, 0) > 0
        ]
        if not candidates:
            if min_vertical > 0 or min_fill > 0:
                self._log_skip(
                    "vertical_requirement_no_candidates",
                    choice=choice,
                    min_vertical=min_vertical,
                    min_fill=min_fill,
                    has_panel=has_panel,
                )
                return False
            return True

        missing = [sp for sp in candidates if sp not in slot_modes]
        if missing:
            self._log_skip(
                "missing_slot_modes",
                choice=choice,
                total=len(candidates),
                missing=len(missing),
            )
            return False

        vertical = sum(
            1
            for sp in candidates
            if slot_modes.get(sp) in ("vertical_fill", "vertical_side")
        )
        vertical_fill = sum(
            1 for sp in candidates if slot_modes.get(sp) == "vertical_fill"
        )

        if vertical < min_vertical or vertical_fill < min_fill:
            self._log_skip(
                "vertical_requirement_low",
                choice=choice,
                vertical=vertical,
                vertical_fill=vertical_fill,
                min_vertical=min_vertical,
                min_fill=min_fill,
                total=len(candidates),
                has_panel=has_panel,
            )
            return False
        return True

    @staticmethod
    def _slot_weight(space: ShelfSpace) -> int:
        return 2 if space.cell_type == "panel" else 1

    def _total_weight(self, spaces: list[ShelfSpace]) -> int:
        return sum(self._slot_weight(s) for s in spaces)

    def _calc_target_weight(self, key: ShelfFillChoice, total_weight: int) -> int:
        if total_weight <= 0:
            return 0
        if key == "one_third":
            return max(1, int(np.ceil(total_weight / 3)))
        if key == "two_third":
            return max(1, int(np.ceil(total_weight * 2 / 3)))
        if key == "full":
            return total_weight
        return 0

    def _build_assignment(
        self,
        *,
        spaces: list[ShelfSpace],
        target_weight: int,
        need_decos: int,
        choice: ShelfFillChoice,
        deco_objects: list[tuple[SingleRigidObject, str, bool]] | None = None,
    ) -> tuple[
        list[ShelfSpace],
        list[tuple[bool, ShelfSpace]],
        dict[ShelfSpace, int],
        set[ShelfSpace],
    ] | None:
        if target_weight <= 0:
            self._log_skip(
                "build_assignment_zero_target",
                target_weight=target_weight,
                need_decos=need_decos,
            )
            return None

        # Step 1: assign deco slots with size filtering (panel ignores width)
        weighted_units: list[ShelfSpace] = []
        for sp in spaces:
            weighted_units.extend([sp] * self._slot_weight(sp))
        if not weighted_units:
            self._log_skip(
                "build_assignment_no_units",
                chosen=0,
            )
            return None

        deco_plan: list[tuple[bool, ShelfSpace]] = []
        deco_counts: dict[ShelfSpace, int] = {}
        unit_counts: dict[ShelfSpace, int] = {}
        used_unit_indices: set[int] = set()
        if need_decos > 0:
            if deco_objects:
                deco_count = min(need_decos, len(deco_objects))
                for deco, _, _ in deco_objects[:deco_count]:
                    deco_r = self._deco_fit_r(deco)
                    req_w = max(
                        float(getattr(deco, "size_x", 0.0) or 0.0),
                        float(getattr(deco, "size_y", 0.0) or 0.0),
                    ) + deco_r
                    req_h = float(getattr(deco, "size_z", 0.0) or 0.0) + deco_r
                    eligible = [
                        i
                        for i, slot in enumerate(weighted_units)
                        if i not in used_unit_indices
                        and slot.height >= req_h
                        and (slot.cell_type == "panel" or slot.width >= req_w)
                    ]
                    if not eligible:
                        self._log_skip(
                            "deco_no_fit_slot",
                            need_decos=need_decos,
                            req_w=req_w,
                            req_h=req_h,
                        )
                        return None
                    pick = random.choice(eligible)
                    used_unit_indices.add(pick)
                    slot = weighted_units[pick]
                    deco_plan.append((len(deco_plan) == 0, slot))
                    deco_counts[slot] = deco_counts.get(slot, 0) + 1
                    unit_counts[slot] = unit_counts.get(slot, 0) + 1
            else:
                unit_count = len(weighted_units)
                for idx in random.sample(
                    range(unit_count), k=min(need_decos, unit_count)
                ):
                    used_unit_indices.add(idx)
                    slot = weighted_units[idx]
                    deco_plan.append((len(deco_plan) == 0, slot))
                    deco_counts[slot] = deco_counts.get(slot, 0) + 1
                    unit_counts[slot] = unit_counts.get(slot, 0) + 1

        # Step 2: sample units by weight (panel=2) until reaching target or deco needs
        required_units = max(target_weight, len(deco_plan))
        selected_units = set(used_unit_indices)
        unit_indices = list(range(len(weighted_units)))
        random.shuffle(unit_indices)
        for idx in unit_indices:
            if len(selected_units) >= required_units:
                break
            if idx in selected_units:
                continue
            selected_units.add(idx)
            slot = weighted_units[idx]
            unit_counts[slot] = unit_counts.get(slot, 0) + 1

        chosen: list[ShelfSpace] = [
            sp for sp in spaces if unit_counts.get(sp, 0) > 0
        ]
        if not chosen:
            self._log_skip(
                "build_assignment_no_slots",
                target_weight=target_weight,
                need_decos=need_decos,
                total_spaces=len(spaces),
            )
            return None

        book_counts: dict[ShelfSpace, int] = {}
        for slot in chosen:
            book_units = max(
                unit_counts.get(slot, 0) - deco_counts.get(slot, 0),
                0,
            )
            if slot.cell_type == "panel":
                if book_units >= 2:
                    book_counts[slot] = 2
                elif book_units == 1:
                    book_counts[slot] = random.choice([1, 2])
                else:
                    book_counts[slot] = 0
            else:
                book_counts[slot] = 1 if book_units > 0 else 0

        # Extra small pile when not full to avoid empty-looking shelves.
        small_pile_slots: set[ShelfSpace] = set()
        if choice != "full":
            candidates: list[ShelfSpace] = []
            for sp in spaces:
                deco_count = deco_counts.get(sp, 0)
                book_count = book_counts.get(sp, 0)
                capacity = self._slot_weight(sp) - deco_count
                if capacity <= 0 or book_count > 0:
                    continue
                candidates.append(sp)
            if candidates:
                extra_slot = random.choice(candidates)
                book_counts[extra_slot] = 1
                small_pile_slots.add(extra_slot)
                if extra_slot not in chosen:
                    chosen.append(extra_slot)

        return chosen, deco_plan, book_counts, small_pile_slots

    def _sample_decorations(self) -> list[tuple[SingleRigidObject, str, bool]]:
        metas = AssetLoader.list_decorations(
            all_tags=["on_shelf"], with_meta=True
        )
        directed_keys = [k for k, m in metas.items() if m.get("directed")]
        nondirected_keys = [k for k, m in metas.items() if not m.get("directed")]

        def _pick(pool: list[str]) -> str | None:
            return random.choice(pool) if pool else None

        dir_key = _pick(directed_keys) or _pick(nondirected_keys)
        non_key = None
        if nondirected_keys:
            pool = [k for k in nondirected_keys if k != dir_key] or nondirected_keys
            non_key = _pick(pool)
        elif dir_key:
            non_key = dir_key

        chosen_keys = [k for k in (dir_key, non_key) if k]
        decos: list[tuple[SingleRigidObject, str, bool]] = []
        for idx, key in enumerate(chosen_keys, start=1):
            _, dir_path = AssetLoader.get_decoration(key)
            meta_directed = metas.get(key, {}).get("directed") is True
            deco_id = f"on_shelf_deco_{idx}"
            deco = SmallDecorationPlacer._load_decoration(
                key=f"on_shelf_{idx}",
                name=deco_id,
                dir_path=dir_path,
                is_rigid=True,
            )
            assert isinstance(deco, SingleRigidObject)
            decos.append((deco, dir_path, meta_directed))
        return decos

    def _select_deco_choice(
        self,
        deco_objects: list[tuple[SingleRigidObject, str, bool]],
        deco_idx: int,
        is_directed_slot: bool,
    ) -> tuple[SingleRigidObject, str, bool] | None:
        if deco_idx >= len(deco_objects):
            self._log_skip(
                "deco_index_out_of_range",
                deco_idx=deco_idx,
                total=len(deco_objects),
            )
            return None

        deco_choice = None
        for i in range(len(deco_objects)):
            cand = deco_objects[(deco_idx + i) % len(deco_objects)]
            if cand[2] == is_directed_slot:
                deco_choice = cand
                break
        return deco_choice or deco_objects[deco_idx]

    def _refresh_deco_choice(
        self,
        deco_objects: list[tuple[SingleRigidObject, str, bool]],
        deco_idx: int,
        is_directed_slot: bool,
    ) -> tuple[SingleRigidObject, str, bool] | None:
        replacement = self._sample_decorations()
        if not replacement:
            return None
        repl = next(
            (r for r in replacement if r[2] == is_directed_slot),
            replacement[0],
        )
        if deco_idx < len(deco_objects):
            deco_objects[deco_idx] = repl
        else:
            deco_objects.append(repl)
        return repl

    def _try_place_decoration(
        self,
        env: StudyRoomEnv,
        space: ShelfSpace,
        deco_objects: list[tuple[SingleRigidObject, str, bool]],
        deco_idx: int,
        is_directed_slot: bool,
        max_retry: int = 1,
    ) -> dict | None:
        deco_choice = self._select_deco_choice(
            deco_objects, deco_idx, is_directed_slot
        )
        if deco_choice is None:
            return None
        deco_obj, src, _ = deco_choice
        if space.cell_type == "cell":
            placed = self._place_deco_in_cell(env, space, deco_obj, src)
        else:
            pile_count = 0
            placed_pair = ShelfPlacer.place_on_panel(
                env,
                space,
                [],
                (deco_obj, src),
                pile_count=pile_count,
                is_bookend=False,
            )
            placed = None if placed_pair is None else placed_pair[1]

        if placed:
            return placed

        self._log_skip(
            "deco_place_exhausted",
            retries=max_retry,
            slot_type=space.cell_type,
            directed=is_directed_slot,
        )
        return None

    def _place_deco_in_cell(
        self,
        env: StudyRoomEnv,
        space: ShelfSpace,
        deco: SingleRigidObject,
        src: str,
    ) -> dict | None:
        deco_r = self._deco_fit_r(deco)
        if (deco.size_y + deco_r) > space.width or (deco.size_z + deco_r) > space.height:
            self._log_skip(
                "deco_too_big_for_cell",
                deco_y=deco.size_y,
                deco_z=deco.size_z,
                width=space.width,
                height=space.height,
            )
            return None

        shelf_rotation = axes_to_rotation(space.facing, np.array([0.0, 0.0, 1.0]))
        yaw = random.uniform(-self._SLOT_DECO_YAW, self._SLOT_DECO_YAW)
        orientation = (R.from_euler("Z", yaw, degrees=True) * shelf_rotation).as_quat(
            scalar_first=True
        )
        position, _ = space.get_world_pose()
        position[2] = position[2] - space.height / 2.0 + SmallDecorationPlacer._DROP_OFFSET_Z

        env.add_or_set_object(deco, position, orientation)
        final_pos, final_ori = deco.get_world_pose()
        return {
            "on_shelf_deco": {
                "name": deco.name,
                "directory": src,
                "position": final_pos.tolist(),
                "orientation": final_ori.tolist(),
            }
        }

    def _rename_deco_meta(self, meta: dict[str, dict], idx: int) -> dict[str, dict]:
        if not meta:
            return {}
        renamed: dict[str, dict] = {}
        for offset, (_, val) in enumerate(meta.items()):
            renamed[f"on_shelf_deco_{idx + offset}"] = val
        return renamed

    def _try_place_books(
        self,
        env: StudyRoomEnv,
        space: ShelfSpace,
        pile_count_override: int | None = None,
        max_retry: int = _BOOK_PLACE_RETRIES,
        *,
        deco_infos: list[dict] | None = None,
        deco_objects: list[tuple[SingleRigidObject, str, bool]] | None = None,
        min_pile_count: int = 1,
        force_max_thickness: bool | None = None,
        small_pile: bool = False,
        mode_tracker: dict[ShelfSpace, str] | None = None,
    ) -> dict | tuple[dict, dict] | None:
        base_force_max = (
            self._force_max_book_thickness
            if force_max_thickness is None
            else force_max_thickness
        )
        if force_max_thickness is None and base_force_max and space.cell_type != "cell":
            # limit the optional hack to typical vertical placements unless explicitly requested
            base_force_max = False
        has_panel_deco = (
            space.cell_type == "panel"
            and deco_infos is not None
            and deco_objects is not None
        )
        panel_pile_count = None
        if space.cell_type == "panel":
            panel_pile_count = (
                pile_count_override if pile_count_override is not None else 0
            )
            panel_pile_count = max(min_pile_count, panel_pile_count, 0)
        attempt = 0
        min_books = max(self._MIN_BOOKS_PER_PILE, min_pile_count)
        while attempt < max_retry:
            pile_force_max = force_max_thickness if force_max_thickness is not None else False
            pile: list[tuple[Book, str]] = []
            book_piles: list[list[tuple[Book, str]]] = []
            allow_empty_pile = has_panel_deco and panel_pile_count == 0
            if space.cell_type == "panel":
                if (not allow_empty_pile) and panel_pile_count and panel_pile_count > 0:
                    for _ in range(panel_pile_count):
                        if small_pile:
                            count = max(
                                random.randint(
                                    self._MIN_BOOKS_PER_PILE,
                                    self._MAX_BOOKS_PER_PILE,
                                ),
                                self._MIN_BOOKS_PER_PILE,
                            )
                            book_piles.append(self._build_fallback_pile(space, count))
                        else:
                            book_piles.append(
                                self._make_book_pile(
                                    space,
                                    min_books=self._MIN_BOOKS_PER_PILE,
                                    force_max_thickness=pile_force_max,
                                )
                            )
                    pile = [b for p in book_piles for b in p]
            else:
                if not allow_empty_pile:
                    if small_pile:
                        count = max(
                            random.randint(
                                self._MIN_BOOKS_PER_PILE,
                                self._MAX_BOOKS_PER_PILE,
                            ),
                            min_books,
                        )
                        pile = self._build_fallback_pile(space, count)
                    else:
                        pile = self._make_book_pile(
                            space,
                            min_books=max(1, min_books),
                            force_max_thickness=pile_force_max,
                        )

            deco_choices: list[tuple[SingleRigidObject, str, bool]] = []
            if (
                deco_infos
                and deco_objects is not None
                and space.cell_type == "panel"
            ):
                for rec in deco_infos:
                    choice = self._select_deco_choice(
                        deco_objects, rec["obj_idx"], rec["is_directed"]
                    )
                    if choice is None:
                        return None
                    deco_choices.append(choice)

            placed_pair: tuple[dict, dict] | None = None
            if space.cell_type == "cell":
                if deco_choices:
                    self._log_skip(
                        "cell_deco_with_books_not_supported",
                        deco_idx=deco_infos[0]["obj_idx"] if deco_infos else -1,
                    )
                    return None

                # decide placement mode early so vertical_fill can request more books
                books_only = [b for b, _ in pile]
                feasible = ShelfPlacer.enumerate_feasible_poses(space, books_only)
                feasible = ShelfPlacer.filter_feasible_modes_by_space(space, feasible)
                if not feasible:
                    self._log_skip(
                        "no_feasible_mode",
                        slot_type=space.cell_type,
                        books=len(pile),
                    )
                    return None
                choice = ShelfPlacer._weighted_choice(
                    feasible, ShelfPlacer._CELL_MODE_WEIGHTS
                )
                choice_force_max = base_force_max if choice == "vertical_side" else False
                min_thickness = (
                    self._MIN_VERTICAL_FILL_THICKNESS
                    if choice == "vertical_fill"
                    else None
                )
                if (
                    (choice_force_max != pile_force_max or min_thickness is not None)
                    and not small_pile
                ):
                    pile = self._make_book_pile(
                        space,
                        min_books=max(1, min_pile_count),
                        force_max_thickness=choice_force_max,
                        min_thickness=min_thickness,
                    )
                    pile_force_max = choice_force_max
                    books_only = [b for b, _ in pile]
                    feasible = ShelfPlacer.enumerate_feasible_poses(space, books_only)
                    feasible = ShelfPlacer.filter_feasible_modes_by_space(
                        space, feasible
                    )
                    if choice not in feasible:
                        self._log_skip(
                            "choice_not_feasible_after_regen",
                            slot_type=space.cell_type,
                            choice=choice,
                            books=len(pile),
                        )
                        return None
                if choice == "vertical_fill" and not small_pile:
                    pile = self._expand_pile_for_vertical_fill(
                        space,
                        pile,
                        force_max_thickness=False,
                        max_books=self._MAX_BOOKS_PER_PILE_VERTICAL_FILL,
                        min_thickness=min_thickness,
                    )

                placed = ShelfPlacer.place_in_cell(env, space, pile, option=choice)
                placed_ok = bool(placed)
            else:
                pile_count = panel_pile_count if panel_pile_count is not None else 0
                placed_pair = ShelfPlacer.place_on_panel(
                    env,
                    space,
                    pile,
                    [(d[0], d[1]) for d in deco_choices] if deco_choices else None,
                    pile_count=pile_count,
                    is_bookend=False,
                    book_piles=book_piles if book_piles else None,
                )
                placed = None if placed_pair is None else placed_pair[0]
                placed_ok = bool(placed_pair) and (
                    bool(placed_pair[0]) or bool(placed_pair[1])
                )

            if placed_ok:
                if mode_tracker is not None and space.cell_type == "cell":
                    mode_tracker[space] = choice
                if deco_choices and placed_pair is not None:
                    return placed_pair[0], placed_pair[1]
                return placed

            self._reset_books(env, pile)
            attempt += 1
        self._log_skip(
            "book_place_exhausted",
            retries=max_retry,
            slot_type=space.cell_type,
            pile_override=pile_count_override,
        )
        # make sure failed attempts leave no stray placements before fallback
        if pile:
            self._reset_books(env, pile)

        if (
            space.cell_type == "panel"
            and deco_objects is not None
            and deco_infos
            and panel_pile_count == 0
        ):
            return None

        fallback_mode = (
            "spine_out_stacking"
            if ShelfPlacer.spine_out_allowed_by_space(space)
            else "bottom_out_stacking"
        )

        # fallback: use the same count rule as normal piles
        fallback_count = max(
            random.randint(self._MIN_BOOKS_PER_PILE, self._MAX_BOOKS_PER_PILE),
            min_books,
        )
        if fallback_mode == "bottom_out_stacking":
            fallback_count = min(fallback_count, ShelfPlacer._MAX_BOTTOM_OUT_BOOKS)
        fallback_pile = self._build_fallback_pile(space, fallback_count)
        fallback_decos: list[tuple[SingleRigidObject, str, bool]] = []
        if (
            deco_objects is not None
            and deco_infos
            and space.cell_type == "panel"
        ):
            for rec in deco_infos:
                choice = self._select_deco_choice(
                    deco_objects, rec["obj_idx"], rec["is_directed"]
                )
                if choice is None:
                    return None
                fallback_decos.append(choice)

        if space.cell_type == "cell":
            while True:
                placed = ShelfPlacer.place_in_cell(
                    env, space, fallback_pile, option=fallback_mode
                )
                if placed:
                    self._log_skip(
                        "fallback_spine_out_success",
                        slot_type=space.cell_type,
                        retries=attempt,
                    )
                    if mode_tracker is not None and space.cell_type == "cell":
                        mode_tracker[space] = fallback_mode
                    return placed
                self._reset_books(env, fallback_pile)
        else:
            fallback_attempt = 0
            fallback_piles: list[list[tuple[Book, str]]] = []
            if panel_pile_count and panel_pile_count > 0:
                fallback_piles = [
                    self._build_fallback_pile(space, fallback_count)
                    for _ in range(panel_pile_count)
                ]
                fallback_pile = [b for p in fallback_piles for b in p]
            while True:
                placed_pair = ShelfPlacer.place_on_panel(
                    env,
                    space,
                    fallback_pile,
                    [(d[0], d[1]) for d in fallback_decos] if fallback_decos else None,
                    pile_count=panel_pile_count if panel_pile_count is not None else 0,
                    mode_override=fallback_mode,
                    is_bookend=False,
                    book_piles=fallback_piles if fallback_piles else None,
                )
                placed = None if placed_pair is None else placed_pair[0]
                placed_ok = bool(placed_pair) and (
                    bool(placed_pair[0]) or bool(placed_pair[1])
                )
                if placed_ok:
                    self._log_skip(
                        "fallback_panel_success",
                        slot_type=space.cell_type,
                        retries=fallback_attempt,
                    )
                    if fallback_decos and placed_pair is not None:
                        return placed_pair[0], placed_pair[1]
                    return placed
                self._reset_books(env, fallback_pile)
                if fallback_decos and has_panel_deco:
                    fallback_attempt += 1
                    if fallback_attempt >= max_retry:
                        self._log_skip(
                            "fallback_panel_exhausted_with_deco",
                            slot_type=space.cell_type,
                            retries=fallback_attempt,
                        )
                        return None

    def _make_book_pile(
        self,
        space: ShelfSpace,
        min_books: int = 1,
        *,
        force_max_thickness: bool = False,
        min_thickness: float | None = None,
    ) -> list[tuple[Book, str]]:
        base_count = max(
            random.randint(self._MIN_BOOKS_PER_PILE, self._MAX_BOOKS_PER_PILE),
            min_books,
            self._MIN_BOOKS_PER_PILE,
        )
        space_h = float(space.height)
        space_w = float(space.width)
        height_cap = min(
            ShelfPlacer._HEIGHT_CAP, max(space_h, space_w) - ShelfPlacer._MARGIN
        )
        height_cap = max(height_cap, 0.0)

        pile: list[tuple[Book, str]] = []

        def _add_one_book():
            book_id, asset_path = random.choice(self._book_assets)
            size = self._sample_or_default_book_size(
                asset_path=asset_path,
                height_upper=height_cap,
                fallback_name="fallback_pile",
                fallback_height=min(height_cap, space_h),
                fallback_width=min(self._FALLBACK_BOOK_WIDTH, space_w),
                fallback_thickness=min(self._FALLBACK_BOOK_THICKNESS, space_h),
                force_max_thickness=force_max_thickness,
                min_thickness=min_thickness,
            )
            book = make_book(self._offset, asset_path, size, step_world=False)
            self._offset += 1
            pile.append((book, asset_path))
            self._name_to_asset[book.name] = (book_id, asset_path)

        for _ in range(base_count):
            _add_one_book()

        return pile

    def _build_fallback_pile(
        self,
        space: ShelfSpace,
        count: int,
    ) -> list[tuple[Book, str]]:
        count = max(int(count), 0)
        if count == 0:
            return []

        pile: list[tuple[Book, str]] = []
        for _ in range(count):
            book_id, asset_path = random.choice(self._book_assets)
            size = self._sample_or_default_book_size(
                asset_path=asset_path,
                height_upper=ShelfPlacer._HEIGHT_CAP,
                fallback_name="fallback_spine_out",
                fallback_height=min(ShelfPlacer._HEIGHT_CAP, float(space.height)),
                fallback_width=min(self._FALLBACK_BOOK_WIDTH, float(space.width)),
                fallback_thickness=min(
                    self._FALLBACK_BOOK_THICKNESS_TABLE, float(space.height)
                ),
                force_max_thickness=False,
                min_thickness=None,
            )
            book = make_book(self._offset, asset_path, size, step_world=False)
            self._offset += 1
            self._name_to_asset[book.name] = (book_id, asset_path)
            pile.append((book, asset_path))
        return pile

    def _expand_pile_for_vertical_fill(
        self,
        space: ShelfSpace,
        pile: list[tuple[Book, str]],
        *,
        force_max_thickness: bool = False,
        max_books: int | None = None,
        min_thickness: float | None = None,
    ) -> list[tuple[Book, str]]:
        usable_w = max(float(space.width) - 2.0 * ShelfPlacer._MARGIN, 0.0)
        if usable_w <= 0:
            return pile

        thickness_sum = sum(b.thickness for b, _ in pile)
        gap_sum = max(len(pile) - 1, 0) * ShelfPlacer._GAP
        max_count = self._MAX_VERTICAL_FILL_BOOKS_DEFAULT if max_books is None else int(max_books)
        max_count = max(1, max_count)

        # reserve one gap worth of slack so random fill ordering still fits
        pack_limit = max(usable_w - ShelfPlacer._GAP, 0.0)

        def _fits_cell(sz: dict) -> bool:
            r = self._book_fit_r_from_size(sz)
            return (sz.get("height", 0.0) + r < float(space.height)) and (
                sz.get("width", 0.0) + r < float(space.depth)
            )

        # try sampling more books, but only if they physically fit given current gap usage
        extra_attempts = 0
        added: list[tuple[Book, str]] = []
        while len(pile) < max_count and extra_attempts < self._EXTRA_BOOK_ATTEMPTS_LIMIT:
            remaining = pack_limit - thickness_sum - gap_sum
            if remaining <= 0:
                break

            book_id, asset_path = random.choice(self._book_assets)
            size = self._sample_or_default_book_size(
                asset_path=asset_path,
                height_upper=min(
                    ShelfPlacer._HEIGHT_CAP,
                    max(float(space.height), float(space.width)) - ShelfPlacer._MARGIN,
                ),
                fallback_name="fallback_pile",
                fallback_height=min(ShelfPlacer._HEIGHT_CAP, float(space.height)),
                fallback_width=min(self._FALLBACK_BOOK_WIDTH, float(space.width)),
                fallback_thickness=min(
                    self._FALLBACK_BOOK_THICKNESS, float(space.height)
                ),
                force_max_thickness=force_max_thickness,
                min_thickness=min_thickness,
            )

            need_gap = ShelfPlacer._GAP if pile else 0.0
            required_span = size.get("thickness", 0.0) + need_gap
            if (not _fits_cell(size)) or (required_span > remaining):
                extra_attempts += 1
                continue

            book = make_book(self._offset, asset_path, size, step_world=False)
            self._offset += 1
            pile.append((book, asset_path))
            added.append((book, asset_path))
            self._name_to_asset[book.name] = (book_id, asset_path)
            thickness_sum += book.thickness
            if len(pile) > 1:
                gap_sum += ShelfPlacer._GAP
            extra_attempts = 0  # reset attempts after a successful add

        # leave slack if we ended up very tight: drop the last added book when space < 2*GAP
        remaining = usable_w - thickness_sum - gap_sum
        if added and len(pile) > 1 and remaining < ShelfPlacer._GAP * 2:
            book, _ = pile.pop()
            thickness_sum -= book.thickness
            if book.name in self._name_to_asset:
                del self._name_to_asset[book.name]
            gap_sum = max(len(pile) - 1, 0) * ShelfPlacer._GAP

        return pile

    @staticmethod
    def _meta_world_to_relative(
        shelf: Shelf,
        meta_world: dict[str, dict] | None,
    ) -> dict[str, dict]:
        if not meta_world:
            return {}

        def _convert_entry(entry: dict) -> dict:
            axes_origin, axes_rotation = shelf.get_axes()
            world_pos = np.array(entry["position"])
            world_ori = np.array(entry["orientation"])
            local_pos, local_ori = to_axes(
                world_pos,
                world_ori,
                axes_origin=axes_origin,
                axes_rotation=axes_rotation,
            )
            out = {k: v for k, v in entry.items() if k != "position"}
            out["translation"] = local_pos.tolist()
            out["orientation"] = local_ori.tolist()
            out["reference"] = "shelf"
            return out

        return {k: _convert_entry(v) for k, v in meta_world.items()}


    def _reset_books(self, env: StudyRoomEnv, books_ws: list[tuple[Book, str]]) -> None:
        for b, _ in books_ws:
            b.prim.set_world_pose(self._RESET_BOOK_POSE)
        env.step()
