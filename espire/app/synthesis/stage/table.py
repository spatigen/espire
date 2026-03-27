"""Table placement stage for synthesized scenes."""

import os
import random
from copy import deepcopy
from typing import Literal, TypeAlias, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.app.synthesis.config import PickCategory, SceneConfig
from espire.app.synthesis.placement.decoration import SmallDecorationPlacer
from espire.app.synthesis.placement.book import DECO_DIST_TH, TablePlacer
from espire.app.synthesis.stage.base import GenerationStage
from espire.app.synthesis.utils import make_book
from espire.simulation.env.core.object import UsdObject
from espire.simulation.env.object.book import Book, BookFace
from espire.simulation.env.object.bookend import Bookend
from espire.simulation.env.object.decoration import RigidDecoration
from espire.simulation.env.study_room import StudyRoomEnv
from espire.simulation.utils.asset import AssetLoader
from espire.simulation.utils.book import get_current_face_center
from espire.simulation.utils.geometry.spatial_transform import (
    OrientedBBox,
    obb_to_obb,
    to_axes,
)
from espire.utils.logger import get_logger

try:
    from isaacsim.core.utils.prims import delete_prim, get_prim_at_path
    from isaacsim.core.prims import SingleRigidPrim
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e

TableChoice: TypeAlias = Literal["directed", "undirected"]
BookSizeKind: TypeAlias = Literal["small", "medium", "large"]


class TablePlacementStage(GenerationStage):
    """Stage that places books and decorations on the table."""

    STR_ID = "on_table@v1"
    LOGGER = get_logger(__qualname__)
    _COUNT_RANGES = {
        # Keep "less" at 2 books: a single book is too trivial for downstream tasks.
        "less": (2, 2),
        "medium": (3, 5),
        "more": (6, 10),
    }

    _MAX_PLACED_BOOKS = 10
    _SIZE_KIND_PROBE = 6
    _MAX_TILT_ORI_ATTEMPTS = 5
    _MAX_TILT_PLACE_ATTEMPTS = 3
    _MAX_VERTICAL_ORI_ATTEMPTS = 10
    _MAX_VERTICAL_PLACE_ATTEMPTS = 5
    _MAX_FLAT_ORI_ATTEMPTS = 10
    _MAX_FLAT_PLACE_ATTEMPTS = 2
    _FINAL_POSE_STEP_COUNT = 50
    _TABLE_HEIGHT_TOL = 1e-2
    _BOOK_VERTICAL_MAX_DEG = 2
    _DECO_VERTICAL_MIN_DEG = 88
    _BOOKEND_ANGLE_MIN_DEG = 10
    _BOOKEND_ANGLE_MAX_DEG = 60
    _STASH_POSITION = (-100.0, 0.0, 0.0)

    def __init__(self, config: SceneConfig):
        """Initialize counters and per-run placement state."""
        super().__init__(config)

        self.placed_books: dict[str, dict] = {}
        self.failed_books: list[str] = []
        self.placed_flat: int = 0
        self.placed_tilted: int = 0
        self.placed_vertical: int = 0
        self._book_modes: dict[str, str] = {}

    _CHOICES = ("directed", "undirected")

    def get_choices(self) -> Sequence[TableChoice]:
        """Return supported table placement choices.

        Returns:
            Sequence of available table placement choices.
        """
        return self._CHOICES

    def _clear(self):
        self.placed_books = {}
        self.failed_books = []
        self.placed_flat = 0
        self.placed_tilted = 0
        self.placed_vertical = 0
        self._book_modes = {}

    def execute(self, key: TableChoice) -> SceneConfig | None:
        """Execute one table placement choice.

        Args:
            key: Table placement choice to execute.

        Returns:
            Updated scene config on success, or None on failure.
        """
        env = self._set_env()
        self._clear()

        # Avoid interfering with the table surface by stashing the robot prim.
        if env.robot is not None:
            env.stop_with_cacheing()
            delete_prim("/World/robot")
            env.play_and_recover()

        new_config = self.config.copy()

        res = SmallDecorationPlacer.place_2_on_table(env, key)
        if res is None:
            self.LOGGER.info(
                "TablePlacementStage: failed to place decorations on table."
            )
            return None
        decos, deco_meta = res

        result = self._place_books_on_table(env, new_config, decos)
        if result is None:
            self.LOGGER.info(
                "TablePlacementStage: book placement returned None (no books placed or planning failed)."
            )
            return None

        placed_meta, available_books = result

        if not placed_meta:
            self.LOGGER.info(
                "TablePlacementStage: no books placed; proceeding to validation."
            )

        if self._validate(env, decos, deco_meta):
            new_config = self._update_config(
                env, new_config, key, placed_meta, deco_meta, available_books
            )
            return new_config

        self.LOGGER.info(
            "TablePlacementStage: validation failed; see validation_errors for details."
        )
        return None

    def _plan_size_kinds(self, pick_category: PickCategory, k: int) -> list[str]:
        """Plan book size kinds while meeting diversity targets."""
        # Probe a small set of kinds to learn label strings (e.g., "small"/"medium"/"large")
        probe = AssetLoader.generate_book_sizes(self._SIZE_KIND_PROBE)
        observed = list(
            {
                AssetLoader.classify_book_size(s["height"], s["width"], s["thickness"])
                for s in probe
            }
        )
        if not observed:
            observed = ["default"]

        need = 0
        if pick_category == "medium":
            need = 2
        elif pick_category == "more":
            need = 3

        # Cap need by how many labels we actually observed
        need = min(need, len(observed))

        # Start with a random multiset that meets need, then fill the rest at random
        rng = random.Random()
        plan = []
        if need > 0:
            plan.extend(rng.sample(observed, need))
        while len(plan) < k:
            plan.append(rng.choice(observed))

        # Shuffle for realism
        rng.shuffle(plan)

        # Ensure the distinct-count really satisfies the constraint
        if need > 0 and len(set(plan)) < need:
            # Force-fix by replacing the first few entries with distinct kinds
            distinct = rng.sample(observed, need)
            plan[:need] = distinct
            rng.shuffle(plan)
        return plan

    def _gen_size_of_kind(self, target_kind: BookSizeKind) -> dict:
        if target_kind == "large":
            ratio = (1, 0, 0)
        elif target_kind == "medium":
            ratio = (0, 1, 0)
        elif target_kind == "small":
            ratio = (0, 0, 1)
        else:
            raise ValueError(f"Unknown size kind: {target_kind}")
        s = AssetLoader.generate_book_sizes(1, ratio)[0]
        kind = AssetLoader.classify_book_size(s["height"], s["width"], s["thickness"])
        assert kind == target_kind
        return s

    def _get_placement_targets(
        self, table_place_type: PickCategory, num_books: int
    ) -> tuple[int, int, int]:
        """Determine placement targets based on table type."""
        flat = tilted = vertical = 0

        if table_place_type == "less":
            # For 1-2 books, sample orientations directly to keep balance.
            choices = random.choices(("flat", "tilted", "vertical"), k=num_books)
            flat = choices.count("flat")
            tilted = choices.count("tilted")
            vertical = choices.count("vertical")

        elif table_place_type == "medium":
            total = random.randint(1, min(2, num_books))
            if random.random() < 0.5:
                flat = random.randint(1, total)
                tilted = total - flat
            else:
                tilted = random.randint(1, total)
                flat = total - tilted
            vertical = max(0, num_books - (flat + tilted))

        elif table_place_type == "more":
            total = random.randint(2, min(3, num_books))
            flat = random.randint(1, total - 1)
            tilted = total - flat
            vertical = max(0, num_books - (flat + tilted))

        else:
            raise ValueError(f"Unknown table_type: {table_place_type}")

        # ensure flat + tilted + vertical == num_books
        while flat + tilted + vertical > num_books:
            if vertical > 0:
                vertical -= 1
            elif tilted > 0:
                tilted -= 1
            elif flat > 0:
                flat -= 1
        while flat + tilted + vertical < num_books:
            vertical += 1

        return flat, tilted, vertical

    def _convert_pose(self, env: StudyRoomEnv, info: dict) -> dict:
        position = np.array(info.pop("position"))
        orientation = np.array(info.pop("orientation"))
        axes_origin, axes_rotation = env.table.get_axes()
        rel_pos, rel_ori = to_axes(
            position, orientation, axes_origin=axes_origin, axes_rotation=axes_rotation
        )
        info["translation"] = rel_pos.tolist()
        info["orientation"] = rel_ori.tolist()
        info["reference"] = "table"

        return info

    def _place_books_on_table(
        self,
        env: StudyRoomEnv,
        config: SceneConfig,
        deco: RigidDecoration | list[RigidDecoration],
    ) -> tuple[dict, list] | None:
        """Place table books while preserving the stage's size-mix targets."""
        candidates = list(config.available_book_list)
        if not candidates:
            self.LOGGER.info(
                "TablePlacementStage: no available book candidates; skipping placement."
            )
            return self.placed_books, list(config.available_book_list)

        if not isinstance(deco, list):
            deco = [deco]
        for d in deco:
            prim: SingleRigidPrim = d.get_rigid_prim()
            prim.disable_rigid_body_physics()
        # Cache decoration OBBs for placement-time checks.
        deco_obbs = [d.get_obb() for d in deco]

        # Determine placement targets
        max_placed = self._MAX_PLACED_BOOKS
        target_total = config.num_books
        if config.pick_category == "more" and target_total < max_placed:
            target_total = max_placed

        exp_flat, exp_tilted, exp_vertical = self._get_placement_targets(
            config.pick_category, target_total
        )
        total_slots = exp_tilted + exp_vertical + exp_flat

        # Plan desired size kinds per slot
        plan_kinds = self._plan_size_kinds(config.pick_category, total_slots)

        # Build a queue of assets for this execute (no replacement)
        queue = random.sample(candidates, k=len(candidates))

        surface = env.table.surface_checker

        # Reset counters
        self.placed_books.clear()
        self.failed_books.clear()
        self.placed_flat = 0
        self.placed_tilted = 0
        self.placed_vertical = 0

        used_sources: set[str] = set()  # actually placed
        seq_id = 0  # monotonically increasing id candidate
        used_ids: set[int] = set()

        def _id_conflict(book_id: int) -> bool:
            name = f"book_{book_id}"
            prim_path = f"/World/Objects/{name}"
            if name in env._objects:
                return True
            if "get_prim_at_path" in globals():
                prim = get_prim_at_path(prim_path)
                if prim and prim.IsValid():
                    return True
            return False

        def _next_seq_id() -> int:
            nonlocal seq_id
            while True:
                candidate = seq_id
                seq_id += 1
                if candidate in used_ids:
                    continue
                if _id_conflict(candidate):
                    continue
                used_ids.add(candidate)
                return candidate

        def _next_asset() -> str | None:
            while queue:
                _, path = queue.pop()  # O(1)
                if path in used_sources:
                    continue
                return path
            return None

        def _try_place_one(asset_path: str, size_kind: str, mode: str) -> bool:
            size = self._gen_size_of_kind(size_kind)  # ensure desired category
            self.LOGGER.info("Try to make book %s", asset_path)
            book_id = _next_seq_id()
            book = make_book(book_id, asset_path, size)

            if mode == "tilted":
                placed = TablePlacer.place_tilted_on_table(
                    book=book,
                    book_path=asset_path,
                    surface=surface,
                    placed_books=self.placed_books,
                    max_ori_attempts=self._MAX_TILT_ORI_ATTEMPTS,
                    max_place_attempts=self._MAX_TILT_PLACE_ATTEMPTS,
                    deco_obbs=deco_obbs,
                )
                if placed is None:
                    self.LOGGER.info(
                        "Failed to place book %s in mode=%s",
                        asset_path,
                        mode,
                    )
                    return False
                book_info, supporters = placed
                if supporters:
                    book_info["supporters"] = supporters
                self.placed_books[book.name] = book_info
                self._book_modes[book.name] = mode
                return True
            if mode == "vertical":
                placed = TablePlacer.place_vertical_on_table(
                    book=book,
                    book_path=asset_path,
                    surface=surface,
                    placed_books=self.placed_books,
                    max_ori_attempts=self._MAX_VERTICAL_ORI_ATTEMPTS,
                    max_place_attempts=self._MAX_VERTICAL_PLACE_ATTEMPTS,
                    deco_obbs=deco_obbs,
                )
                if placed is None:
                    self.LOGGER.info(
                        "Failed to place book %s in mode=%s",
                        asset_path,
                        mode,
                    )
                    return False
                book_info, _ = placed
                self.placed_books[book.name] = book_info
                self._book_modes[book.name] = mode
                return True
            if mode == "horizontal":
                placed = TablePlacer.place_flat_on_table(
                    book=book,
                    book_path=asset_path,
                    surface=surface,
                    placed_books=self.placed_books,
                    max_ori_attempts=self._MAX_FLAT_ORI_ATTEMPTS,
                    max_place_attempts=self._MAX_FLAT_PLACE_ATTEMPTS,
                    deco_obbs=deco_obbs,
                )
                if placed is None:
                    self.LOGGER.info(
                        "Failed to place book %s in mode=%s",
                        asset_path,
                        mode,
                    )
                    return False
                book_info, supporters = placed
                if supporters:
                    book_info["supporters"] = supporters
                self.placed_books[book.name] = book_info
                self._book_modes[book.name] = mode
                return True
            return False

        idx_kind = 0

        asset_exhausted = False
        hit_max_logged = False

        def _mark_exhausted() -> None:
            nonlocal asset_exhausted
            if not asset_exhausted:
                self.LOGGER.info(
                    "TablePlacementStage: asset queue exhausted; stopping placement early."
                )
            asset_exhausted = True

        def _reached_max() -> bool:
            nonlocal hit_max_logged
            if len(self.placed_books) >= max_placed:
                if not hit_max_logged:
                    self.LOGGER.info(
                        "TablePlacementStage: reached max placed books (%d); stopping placement.",
                        max_placed,
                    )
                    hit_max_logged = True
                return True
            return False

        # --- Fill flat slots using the first exp_tilted planned kinds ---
        for _ in range(exp_flat):
            if asset_exhausted:
                break
            if _reached_max():
                break
            desired_kind = plan_kinds[idx_kind]
            idx_kind += 1
            while True:
                asset_path = _next_asset()
                if asset_path is None:
                    _mark_exhausted()
                    break
                if _try_place_one(asset_path, desired_kind, "horizontal"):
                    self.placed_flat += 1
                    used_sources.add(asset_path)
                    break
                else:
                    # failed: rotate to next asset; keep this asset available for future executes
                    self.failed_books.append(f"horizontal:{asset_path}")
                    continue
            if asset_exhausted:
                break

        # --- Fill tilted slots using the first exp_tilted planned kinds ---
        for _ in range(exp_tilted):
            if asset_exhausted:
                break
            if _reached_max():
                break
            desired_kind = plan_kinds[idx_kind]
            idx_kind += 1
            while True:
                asset_path = _next_asset()
                if asset_path is None:
                    _mark_exhausted()
                    break
                if _try_place_one(asset_path, desired_kind, "tilted"):
                    self.placed_tilted += 1
                    used_sources.add(asset_path)
                    break
                else:
                    # failed: rotate to next asset; keep this asset available for future executes
                    self.failed_books.append(f"tilted:{asset_path}")
                    continue
            if asset_exhausted:
                break

        # --- Fill vertical slots with the remaining planned kinds ---
        for _ in range(exp_vertical):
            if asset_exhausted:
                break
            if _reached_max():
                break
            desired_kind = plan_kinds[idx_kind]
            idx_kind += 1
            while True:
                asset_path = _next_asset()
                if asset_path is None:
                    _mark_exhausted()
                    break
                if _try_place_one(asset_path, desired_kind, "vertical"):
                    self.placed_vertical += 1
                    used_sources.add(asset_path)
                    break
                else:
                    self.failed_books.append(f"vertical:{asset_path}")
                    continue
            if asset_exhausted:
                break

        self.LOGGER.info(
            "TablePlacementStage: initially placed %d flat, %d tilted and %d vertical books.",
            self.placed_flat,
            self.placed_tilted,
            self.placed_vertical,
        )

        # Only remove successfully placed assets from availability
        new_available = [
            c for c in config.available_book_list if c[1] not in used_sources
        ]

        return self.placed_books, new_available

    def _update_config(
        self,
        env: StudyRoomEnv,
        config: SceneConfig,
        choice: str,
        placed_books: dict,
        deco_meta: dict,
        available_books: list,
    ) -> SceneConfig:
        """Update config with placed books and decoration metadata."""
        config.stage_info[self.__class__.__name__] = choice

        for name, info in placed_books.items():
            new_info = self._convert_pose(env, info)
            if "supporters" in new_info and len(new_info["supporters"]) > 0:
                new_info["supporters"] = [
                    self._convert_pose(env, s) for s in new_info["supporters"]
                ]
            placed_books[name] = new_info

        # Add placed books to the raw config
        existing_books = config.raw_config.get("books", {}) or {}
        merged_books = dict(existing_books)
        merged_books.update(placed_books)
        config.raw_config["books"] = merged_books

        # Add decoration metadata if present
        if deco_meta:
            config.raw_config.setdefault("decorations", {}).update(deco_meta)

        config.available_book_list = available_books
        config.placed_books += len(placed_books)

        return config

    _DIST_TH = DECO_DIST_TH

    def _validate(
        self,
        env: StudyRoomEnv,
        deco: list[RigidDecoration] | None,
        deco_meta: dict[str, dict] | None,
    ) -> bool:
        """
        Validate table-placed books.

        Rules:
        1) Total count must be within pick_category range.
        2) All placed books must produce valid OBBs.
        3) Pairwise GJK check: no overlap, distance >= _DIST_TH.
        4) Reapply config poses, step, and run final pose checks.
        """
        errors: list[str] = []

        deco_obbs = [d.get_obb() for d in deco or []]
        removed = self._prune_conflicts(env, deco_obbs)
        if removed:
            self.LOGGER.info(
                "TablePlacementStage: removed conflicted books: %s",
                ", ".join(removed),
            )
        self.LOGGER.info(
            "TablePlacementStage: remaining books after pruning: %d",
            len(self.placed_books),
        )

        # 1) Enforce total count range by pick_category
        total_min, total_max = self._COUNT_RANGES.get(
            self.config.pick_category,
            (self.config.num_books, self.config.num_books),
        )
        total_placed = len(self.placed_books)
        if not (total_min <= total_placed <= total_max):
            msg = f"total placed {total_placed} not in [{total_min}, {total_max}]"
            errors.append(msg)
            self.LOGGER.info("TablePlacementStage validation failed.")
            self.LOGGER.info("  %s", msg)
            return False

        # Require orientation diversity for "medium" and "more"
        if self.config.pick_category in {"medium", "more"}:
            present = 0
            present += 1 if self.placed_flat > 0 else 0
            present += 1 if self.placed_tilted > 0 else 0
            present += 1 if self.placed_vertical > 0 else 0
            required = 2 if self.config.pick_category == "medium" else 3
            if present < required:
                msg = (
                    f"missing required orientations for '{self.config.pick_category}': "
                    f"need {required}, have {present}"
                )
                errors.append(msg)
                self.LOGGER.info("TablePlacementStage validation failed.")
                self.LOGGER.info("  %s", msg)
                return False

        # 2) Build OBB groups for books (book + supporters)
        obb_groups: dict[str, list[OrientedBBox]] = {}
        missing_obb: list[str] = []
        for name, info in (self.placed_books or {}).items():
            group = self._collect_group_obbs(info)
            if not group:
                missing_obb.append(name)
            else:
                obb_groups[name] = group

        # Fail if we have books but no OBBs
        if self.placed_books and missing_obb:
            errors.append(f"failed to build OBB for: {', '.join(missing_obb)}")
            return False

        # 3) Pairwise GJK validation (book groups)
        names = list(obb_groups.keys())
        for i in range(len(names)):
            ni = names[i]
            for j in range(i + 1, len(names)):
                nj = names[j]
                if self._groups_conflict(obb_groups[ni], obb_groups[nj]):
                    errors.append(f"'{ni}' conflicts with '{nj}'.")

        # 4) Reapply config poses and step before final pose checks.
        final_books_cfg = self._build_final_books_config(env)
        self._apply_config_pose(env, final_books_cfg, deco_meta or {})
        for _ in range(self._FINAL_POSE_STEP_COUNT):
            env.world.step(render=False)

        # If final pose checks fail, drop the problematic books and continue
        # as long as total count remains within the category range.
        pose_errors = self._final_pose_checks(env, deco or [])
        if pose_errors:
            dropped = self._drop_problematic_books(env, pose_errors)
            if dropped:
                self.LOGGER.info(
                    "TablePlacementStage: dropped books due to pose/alignment checks: %s",
                    ", ".join(dropped),
                )
            # Re-run pose checks after pruning
            final_books_cfg = self._build_final_books_config(env)
            self._apply_config_pose(env, final_books_cfg, deco_meta or {})
            for _ in range(self._FINAL_POSE_STEP_COUNT):
                env.world.step(render=False)
            pose_errors = self._final_pose_checks(env, deco or [])
        errors.extend(pose_errors)

        if errors:
            self.LOGGER.info("TablePlacementStage validation failed.")
            for e in errors:
                self.LOGGER.info("  %s", e)

        return len(errors) == 0

    def _drop_problematic_books(
        self, env: StudyRoomEnv, errors: list[str]
    ) -> list[str]:
        """Remove books referenced by final pose errors."""
        dropped: list[str] = []
        if not errors:
            return dropped
        for e in errors:
            if not e.startswith("book '"):
                continue
            # Formats:
            # "book 'X' pose invalid"
            # "book 'X' missing supporter name"
            # "book 'X' not aligned with bookend 'Y'"
            name = e.split("'", 2)[1]
            info = (self.placed_books or {}).get(name)
            if info is None:
                continue
            self._stash_book_group(env, name, info)
            self.placed_books.pop(name, None)
            if name in self._book_modes:
                self._book_modes.pop(name, None)
            dropped.append(name)
        if dropped:
            self._recount_modes()
        return dropped

    def _pose_from_info(self, info: dict) -> tuple[np.ndarray, np.ndarray] | None:
        position = info.get("position")
        if position is None:
            position = info.get("translation")
        orientation = info.get("orientation")
        if position is None or orientation is None:
            return None
        return np.array(position, dtype=np.float64), np.array(orientation, dtype=float)

    def _build_book_obb(self, info: dict) -> OrientedBBox | None:
        pose = self._pose_from_info(info)
        if pose is None:
            return None
        pos, ori = pose
        sz = info.get("size") or {}
        if not all(k in sz for k in ("height", "width", "thickness")):
            return None
        rot = R.from_quat(ori, scalar_first=True)
        h, w, t = sz["height"], sz["width"], sz["thickness"]
        return OrientedBBox(
            center=np.array(pos, dtype=np.float64),
            axes=rot,
            half_extent=(h * 0.5, w * 0.5, t * 0.5),
        )

    def _build_supporter_obb(self, info: dict) -> OrientedBBox | None:
        pose = self._pose_from_info(info)
        if pose is None:
            return None
        pos, ori = pose
        size = info.get("size")
        if not isinstance(size, (list, tuple)) or len(size) != 3:
            return None
        rot = R.from_quat(ori, scalar_first=True)
        return OrientedBBox(
            center=np.array(pos, dtype=np.float64),
            axes=rot,
            half_extent=(size[0] * 0.5, size[1] * 0.5, size[2] * 0.5),
        )

    def _collect_group_obbs(self, info: dict) -> list[OrientedBBox]:
        obbs: list[OrientedBBox] = []
        book_obb = self._build_book_obb(info)
        if book_obb is not None:
            obbs.append(book_obb)
        for supporter in info.get("supporters") or []:
            supporter_obb = self._build_supporter_obb(supporter)
            if supporter_obb is not None:
                obbs.append(supporter_obb)
        return obbs

    def _obbs_conflict(self, a: OrientedBBox, b: OrientedBBox) -> bool:
        is_overlap, dist = obb_to_obb(a, b)
        if is_overlap:
            return True
        if not np.isfinite(dist):
            return True
        return dist < float(self._DIST_TH)

    def _groups_conflict(
        self, group_a: list[OrientedBBox], group_b: list[OrientedBBox]
    ) -> bool:
        for oa in group_a:
            for ob in group_b:
                if self._obbs_conflict(oa, ob):
                    return True
        return False

    def _recount_modes(self) -> None:
        self.placed_flat = sum(
            1 for m in self._book_modes.values() if m == "horizontal"
        )
        self.placed_tilted = sum(
            1 for m in self._book_modes.values() if m == "tilted"
        )
        self.placed_vertical = sum(
            1 for m in self._book_modes.values() if m == "vertical"
        )

    def _stash_prim(
        self,
        env: StudyRoomEnv,
        prim_path: str,
        name: str | None = None,
    ) -> None:
        try:
            prim = SingleRigidPrim(prim_path, name or prim_path.rsplit("/", 1)[-1])
            prim.set_world_pose(self._STASH_POSITION, [1, 0, 0, 0])
        except Exception as exc:
            self.LOGGER.warning(
                "TablePlacementStage: failed to stash prim %s: %s", prim_path, exc
            )

        if name is None:
            return

        # Remove from env caches to avoid "zombie" objects.
        if name in env._objects:
            env._objects.pop(name, None)
        env._obstacles = [o for o in env._obstacles if o.name != name]
        if name in env.books:
            env.books.pop(name, None)

    def _stash_book_group(
        self,
        env: StudyRoomEnv,
        book_name: str,
        info: dict,
    ) -> None:
        self._stash_prim(env, f"/World/Objects/{book_name}", book_name)
        for supporter in info.get("supporters") or []:
            supporter_name = supporter.get("name")
            if supporter_name:
                self._stash_prim(
                    env,
                    f"/World/Objects/{supporter_name}",
                    supporter_name,
                )

    def _prune_conflicts(
        self,
        env: StudyRoomEnv,
        deco_obbs: list[OrientedBBox],
    ) -> list[str]:
        removed: list[str] = []
        order = list((self.placed_books or {}).keys())
        order_index = {name: idx for idx, name in enumerate(order)}
        groups: dict[str, list[OrientedBBox]] = {}

        # 1) Remove entries with missing OBBs.
        for name, info in (self.placed_books or {}).items():
            group = self._collect_group_obbs(info)
            if not group:
                removed.append(name)
                self._stash_book_group(env, name, info)
                continue
            groups[name] = group

        # 2) Remove any book that conflicts with decorations.
        for name in list(groups.keys()):
            group = groups[name]
            if any(self._groups_conflict(group, [d]) for d in deco_obbs):
                removed.append(name)
                info = self.placed_books.get(name)
                if info is not None:
                    self._stash_book_group(env, name, info)
                groups.pop(name, None)

        # 3) Resolve book-book conflicts with a greedy minimal-removal pass.
        names = list(groups.keys())
        adj: dict[str, set[str]] = {n: set() for n in names}
        for i, ni in enumerate(names):
            gi = groups[ni]
            for nj in names[i + 1 :]:
                if self._groups_conflict(gi, groups[nj]):
                    adj[ni].add(nj)
                    adj[nj].add(ni)

        while True:
            conflict_nodes = [n for n, neigh in adj.items() if neigh]
            if not conflict_nodes:
                break
            candidate = max(
                conflict_nodes,
                key=lambda n: (len(adj[n]), order_index.get(n, -1)),
            )
            info = self.placed_books.get(candidate)
            if info is not None:
                self._stash_book_group(env, candidate, info)
            removed.append(candidate)
            for neighbor in list(adj[candidate]):
                adj[neighbor].discard(candidate)
            adj.pop(candidate, None)
            groups.pop(candidate, None)

        kept: dict[str, dict] = {}
        kept_modes: dict[str, str] = {}
        for name in order:
            if name in groups:
                info = self.placed_books.get(name)
                if info is None:
                    continue
                kept[name] = info
                if name in self._book_modes:
                    kept_modes[name] = self._book_modes[name]

        self.placed_books = kept
        self._book_modes = kept_modes
        self._recount_modes()
        return removed

    def _build_final_books_config(self, env: StudyRoomEnv) -> dict[str, dict]:
        # Build the same table-relative config that will be serialized.
        books_cfg: dict[str, dict] = {}
        for name, info in (self.placed_books or {}).items():
            new_info = self._convert_pose(env, deepcopy(info))
            if "supporters" in new_info and len(new_info["supporters"]) > 0:
                new_info["supporters"] = [
                    self._convert_pose(env, deepcopy(s))
                    for s in new_info["supporters"]
                ]
            books_cfg[name] = new_info
        return books_cfg

    def _apply_config_pose(
        self,
        env: StudyRoomEnv,
        books_cfg: dict[str, dict],
        deco_meta: dict[str, dict],
    ) -> None:
        # Apply config poses directly without add_or_set_object.
        for name, cfg in books_cfg.items():
            book_obj = env.get_object(name)
            if book_obj is None:
                self.LOGGER.info("TablePlacementStage: missing book in env: %s", name)
                continue
            pos, ori = env._resolve_pose_from_cfg(
                cfg, reference=cfg.get("reference", None)
            )
            book_obj.prim.set_world_pose(pos, ori)

            for sup_cfg in cfg.get("supporters") or []:
                sup_name = sup_cfg.get("name")
                if not sup_name:
                    continue
                sup_obj = env.get_object(sup_name)
                if sup_obj is None:
                    self.LOGGER.info(
                        "TablePlacementStage: missing bookend in env: %s", sup_name
                    )
                    continue
                sup_pos, sup_ori = env._resolve_pose_from_cfg(
                    sup_cfg, reference=sup_cfg.get("reference", None)
                )
                sup_obj.prim.set_world_pose(sup_pos, sup_ori)

        for deco_id, deco_cfg in (deco_meta or {}).items():
            deco_name = deco_cfg.get("name")
            deco_obj = env.get_object(deco_id)
            if deco_obj is None and deco_name:
                deco_obj = env.get_object(deco_name)
            if deco_obj is None:
                self.LOGGER.info(
                    "TablePlacementStage: missing decoration in env: %s", deco_id
                )
                continue
            deco_pos, deco_ori = env._resolve_pose_from_cfg(
                deco_cfg, reference=deco_cfg.get("reference", None)
            )
            deco_obj.prim.set_world_pose(deco_pos, deco_ori)

    def _check_vertical(self, obj: UsdObject, is_deco: bool = False) -> bool:
        _, quat = obj.get_world_pose()
        rot = R.from_quat(quat, scalar_first=True)
        x_dir = rot.apply([1, 0, 0])
        z_axis = np.array([0.0, 0.0, 1.0])
        cos_angle = np.dot(x_dir, z_axis) / (
            np.linalg.norm(x_dir) * np.linalg.norm(z_axis)
        )
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        if is_deco:
            return angle > np.deg2rad(self._DECO_VERTICAL_MIN_DEG)
        return angle < np.deg2rad(self._BOOK_VERTICAL_MAX_DEG)

    def _check_height_on_table(
        self, env: StudyRoomEnv, obj: UsdObject, with_local: bool = True
    ) -> bool:
        pos, _ = obj.get_world_pose()
        if with_local:
            local_h = obj.get_obb().get_center_height_offset()
            height = pos[2] - local_h
        else:
            height = pos[2]
        return height >= env.table.height - self._TABLE_HEIGHT_TOL

    def _check_xy_on_table(self, env: StudyRoomEnv, obj: UsdObject) -> bool:
        x_mid, x_size = env.table.center_x, env.table.size_x
        y_mid, y_size = env.table.center_y, env.table.size_y
        x_min, x_max = (x_mid - x_size / 2, x_mid + x_size / 2)
        y_min, y_max = (y_mid - y_size / 2, y_mid + y_size / 2)
        corners = obj.get_obb().get_corners()
        for p in corners:
            if p[0] < x_min or p[0] > x_max or p[1] < y_min or p[1] > y_max:
                return False
        return True

    def _is_point_above_obb(
        self,
        pos: np.ndarray,
        obb: OrientedBBox,
        z_tolerance: float = 1e-3,
        using_center: bool = False,
    ) -> bool:
        local = obb.axes.inv().apply(pos - obb.center)
        inside_xy = (
            -obb.half_extent[0] <= local[0] <= obb.half_extent[0]
            and -obb.half_extent[1] <= local[1] <= obb.half_extent[1]
        )
        if using_center:
            above_z = local[2] > z_tolerance
        else:
            above_z = local[2] > obb.half_extent[2] + z_tolerance
        return inside_xy and above_z

    def _check_without_bookend(
        self, env: StudyRoomEnv, book: Book, reference: str
    ) -> bool:
        if reference == "table":
            return (
                self._check_vertical(book)
                and self._check_height_on_table(env, book)
                and self._check_xy_on_table(env, book)
            )
        return True

    def _check_with_bookend(
        self,
        env: StudyRoomEnv,
        book: Book,
        bookend: Bookend,
        is_flat_bookend: bool = False,
    ) -> bool:
        if not self._check_height_on_table(env, book):
            return False
        if not self._check_xy_on_table(env, book):
            return False
        if not self._check_xy_on_table(env, bookend):
            return False
        if not self._check_vertical(bookend, is_deco=True):
            return False
        if is_flat_bookend:
            book_pos, _ = book.get_world_pose()
            obb = bookend.get_obb()
            if not self._is_point_above_obb(book_pos, obb):
                return False
            bookend_height = bookend.size_z
            min_height = env.table.height + bookend_height - self._TABLE_HEIGHT_TOL
            return book_pos[2] >= min_height

        pos, quat = book.get_world_pose()
        rot = R.from_quat(quat, scalar_first=True)
        x_dir = rot.apply([1, 0, 0])
        z_axis = np.array([0.0, 0.0, 1.0])
        cos_angle = np.dot(x_dir, z_axis) / (
            np.linalg.norm(x_dir) * np.linalg.norm(z_axis)
        )
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)

        if angle > np.deg2rad(self._BOOKEND_ANGLE_MAX_DEG):
            return False
        if angle < np.deg2rad(self._BOOKEND_ANGLE_MIN_DEG):
            return False
        obb = bookend.get_obb()
        refer = get_current_face_center(book, BookFace.TOP_EDGE)
        return self._is_point_above_obb(refer, obb, using_center=True)

    def _check_deco_on_table(self, env: StudyRoomEnv, deco: RigidDecoration) -> bool:
        return self._check_height_on_table(
            env, deco, with_local=False
        ) and self._check_vertical(deco, is_deco=True) and self._check_xy_on_table(
            env, deco
        )

    def _final_pose_checks(
        self, env: StudyRoomEnv, decos: list[RigidDecoration]
    ) -> list[str]:
        errors: list[str] = []
        for name, book_info in (self.placed_books or {}).items():
            book_obj = env.get_object(name)
            if book_obj is None:
                errors.append(f"book '{name}' missing in env")
                continue

            supporters = book_info.get("supporters", [])
            reference = book_info.get("reference", "table")
            if not supporters:
                if not self._check_without_bookend(env, book_obj, reference):
                    errors.append(f"book '{name}' pose invalid")
            else:
                for supporter in supporters:
                    sup_name = supporter.get("name")
                    if not sup_name:
                        errors.append(f"book '{name}' missing supporter name")
                        continue
                    bookend_obj = env.get_object(sup_name)
                    if bookend_obj is None:
                        errors.append(f"bookend '{sup_name}' missing for '{name}'")
                        continue
                    if not isinstance(bookend_obj, Bookend):
                        errors.append(
                            f"bookend '{sup_name}' has wrong type for '{name}'"
                        )
                        continue
                    sup_path = str(supporter.get("path", "")).replace("\\", "/")
                    is_flat_bookend = "bookends/flat" in sup_path
                    if not self._check_with_bookend(
                        env,
                        book_obj,
                        bookend_obj,
                        is_flat_bookend=is_flat_bookend,
                    ):
                        errors.append(
                            f"book '{name}' not aligned with bookend '{sup_name}'"
                        )

        for deco in decos:
            if deco.name == "geometric sphere":
                continue
            if not self._check_deco_on_table(env, deco):
                errors.append(f"deco '{deco.name}' pose invalid")

        return errors
