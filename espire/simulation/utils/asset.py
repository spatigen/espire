"""Asset loading and management utilities for the ESR simulation framework.

This module provides utilities for:
- Book assets discovery and size utilities
- Texture files and OmniPBR material creation (wall/shelf/floor)
- Decoration assets indexing with flat layout and tag-based classification (from info.yml)
- Table assets discovery

Public key convention:
- For decorations and tables, the external key is the rel_path from the assets root
  (get_assets_path()), e.g. "decoration/fan/2". Keys uniquely identify assets.
- Name is a human-readable value from info.yml and is NOT used as a key.
"""

from __future__ import annotations

import os
import random
import hashlib
from pathlib import Path
from typing import Literal, get_args, Iterable

import numpy as np
import yaml
from espire.utils.path import get_assets_path

try:
    # Available only inside Isaac Sim runtime. Keep import guarded.
    from isaacsim.core.api.materials import OmniPBR
    from pxr import Sdf
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


class AssetLoader:
    """Central static utility for asset discovery and metadata."""

    @staticmethod
    def _prune_hidden_dirs(dirnames: list[str]) -> None:
        """Prevent tool/cache directories from being indexed as assets."""
        dirnames[:] = [name for name in dirnames if not name.startswith(".")]

    # ------------------------------------------------------------------
    # Books
    # ------------------------------------------------------------------

    @staticmethod
    def get_book_list() -> list[tuple[str, str]]:
        """Return [(book_id, abs_path)] for assets/books/<id> with info.yml present."""
        books_path = get_assets_path() / "books"
        if not books_path.exists():
            raise FileNotFoundError(f"Books directory not found: {books_path}")

        out: list[tuple[str, str]] = []
        for item in books_path.iterdir():
            if item.is_dir() and item.name.isdigit() and (item / "info.yml").exists():
                out.append((item.name, str(item)))
        return out

    TextureCategory = Literal["wall", "shelf", "floor", "ceiling", "background"]

    _textures_by_cat: dict[str, dict[str, str]] | None = None

    @staticmethod
    def _load_texture_paths(directory: str | Path) -> dict[str, str]:
        """Map file stem -> absolute path for JPG/PNG images in a directory."""
        exts: Iterable[str] = ("*.jpg", "*.jpeg", "*.png", "*.hdr")
        dirpath = Path(directory)
        out: dict[str, str] = {}
        if not dirpath.exists():
            return out
        for pat in exts:
            for path in dirpath.glob(pat):
                out[path.stem] = str(path.resolve())
        return out

    @staticmethod
    def _load_all_textures(root: str | Path) -> dict[str, dict[str, str]]:
        """Return {category: {stem: abspath}} for wall/, shelf/, floor/."""
        root = Path(root)
        result = {}
        for key in get_args(AssetLoader.TextureCategory):
            result[key] = AssetLoader._load_texture_paths(root / key)
        return result

    @staticmethod
    def _ensure_textures_loaded() -> None:
        if AssetLoader._textures_by_cat is None:
            AssetLoader._textures_by_cat = AssetLoader._load_all_textures(
                get_assets_path() / "Textures"
            )

    @staticmethod
    def list_textures(
        category: TextureCategory | None = None,
    ) -> dict[str, str] | dict[str, dict[str, str]]:
        """List textures by category.

        If category is None, return all categories; otherwise return that category only.
        """
        AssetLoader._ensure_textures_loaded()
        assert AssetLoader._textures_by_cat is not None
        return (
            AssetLoader._textures_by_cat
            if category is None
            else AssetLoader._textures_by_cat.get(category, {})
        )

    @staticmethod
    def reload_textures() -> None:
        """Force re-scan of texture folders."""
        AssetLoader._textures_by_cat = AssetLoader._load_all_textures(
            get_assets_path() / "Textures"
        )

    @staticmethod
    def get_texture_material(
        category: TextureCategory,
        key: str | None = None,
        *,
        prim_prefix: str = "/World/CustomMaterials",
    ):
        """
        Create an OmniPBR material from textures in a category.

        Returns:
            OmniPBR instance or None if unavailable (e.g., outside Isaac runtime).
        """
        AssetLoader._ensure_textures_loaded()
        if AssetLoader._textures_by_cat is None:
            return None

        tex_map = AssetLoader._textures_by_cat.get(category, {})
        if not tex_map:
            return None

        if key is None:
            key = random.choice(list(tex_map.keys()))
        if key not in tex_map:
            return None

        texture_path = tex_map[key]
        suffix = hashlib.md5(f"{category}:{key}".encode()).hexdigest()[:8]

        # HACK
        if category == "floor":
            scale = np.array((0.2, 0.2))
        else:
            scale = np.array((1.0, 1.0))

        mat = OmniPBR(
            prim_path=f"{prim_prefix}/{category}/md5_{suffix}",
            name=f"{category}:{key}",
            texture_path=texture_path,
            texture_scale=scale,
        )
        mat.shaders_list[0].CreateInput(
            "world_or_object", Sdf.ValueTypeNames.Bool
        ).Set(True)
        return mat

        return None

    @staticmethod
    def get_wall_texture(key: str | None = None):
        """Fetch a wall material by key, or choose one at random."""
        return AssetLoader.get_texture_material("wall", key)

    @staticmethod
    def get_shelf_texture(key: str | None = None):
        """Fetch a shelf material by key, or choose one at random."""
        return AssetLoader.get_texture_material("shelf", key)

    @staticmethod
    def get_ground_texture(key: str | None = None):
        r"""Fetch a floor material by key, or choose one at random.

        Note: texture category is stored as ``floor``, not ``ground``.
        """
        return AssetLoader.get_texture_material("floor", key)
    
    @staticmethod
    def list_background_textures():
        """List available HDR background textures keyed by stem name."""
        exts: Iterable[str] = ("*.hdri")
        dirpath = get_assets_path() / "Textures" / "background"
        out: dict[str, str] = {}
        if not dirpath.exists():
            return out
        for pat in exts:
            for path in dirpath.glob(pat):
                out[path.stem] = str(path.resolve())
        return out

    # Flat decoration metadata keyed by the asset path relative to assets root.
    _decor_meta: dict[str, dict] | None = None

    @staticmethod
    def _read_info_yaml(dir_path: Path) -> dict:
        """Read info.yml in a directory; return {} if missing/invalid."""
        info_file = dir_path / "info.yml"
        if not info_file.exists():
            return {}
        try:
            with info_file.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _nearest_non_digit_folder(parts: list[str]) -> str | None:
        """Return the right-most non-digit folder name as a coarse type hint."""
        for p in reversed(parts):
            if not p.isdigit():
                return p
        return None

    @staticmethod
    def _scan_decorations() -> dict[str, dict]:
        """
        Recursively index decoration folders containing info.yml under assets_root.

        Keys in the returned dict are relative paths from the assets root.
        """
        base = get_assets_path()
        deco_root = base / "decoration"
        meta: dict[str, dict] = {}

        if not deco_root.exists():
            return meta

        for dirpath, dirnames, filenames in os.walk(deco_root):
            AssetLoader._prune_hidden_dirs(dirnames)
            dpath = Path(dirpath)
            if "info.yml" not in filenames:
                continue

            info = AssetLoader._read_info_yaml(dpath)
            # Require Name to avoid unstable folder-based naming
            if "Name" not in info:
                continue

            rel_key = dpath.relative_to(base).as_posix()
            parts = rel_key.split("/")

            display_name = info.get("Name")
            usd_path = info.get("UsdPath")
            directed = info.get("Deco", {}).get("Directed")
            size = info.get("Deco", {}).get("Size")
            def_scale = info.get("DefaultUnitScale")

            # Tags ONLY from info.yml
            raw_tags = info.get("Tags", []) or []
            tags = {str(t) for t in raw_tags if t}

            # Type/id heuristics (metadata only)
            type_hint = AssetLoader._nearest_non_digit_folder(parts) or "misc"
            leaf = parts[-1] if parts else "unknown"
            asset_id = leaf if leaf.isdigit() else leaf

            meta[rel_key] = {
                "key": rel_key,
                "name": display_name,
                "usd_path": usd_path,
                "directed": directed,
                "size": size,
                "default_unit_scale": def_scale,
                "tags": tags,
                "type": type_hint,
                "id": asset_id,
                "raw_info": info,
            }

        return meta

    @staticmethod
    def _ensure_decor_index() -> None:
        if AssetLoader._decor_meta is None:
            AssetLoader._decor_meta = AssetLoader._scan_decorations()

    @staticmethod
    def reload_decorations() -> None:
        """Force rebuild of the decoration meta index."""
        AssetLoader._decor_meta = None
        AssetLoader._ensure_decor_index()

    @staticmethod
    def list_decorations(
        *,
        all_tags: Iterable[str] | None = None,
        any_tags: Iterable[str] | None = None,
        none_tags: Iterable[str] | None = None,
        types: Iterable[str] | None = None,
        with_meta: bool = False,
    ) -> dict[str, str] | dict[str, dict]:
        """
        List decorations with tag-based filtering.

        Filters:
            - all_tags: select items containing all of these tags (info.yml only)
            - any_tags: select items containing any of these tags
            - none_tags: exclude items containing any of these tags
            - types: restrict by inferred type (nearest non-digit folder or "misc") for convenience

        Returns:
            - if with_meta=False (default): {key: name}
            - if with_meta=True: {key: meta}
        """
        AssetLoader._ensure_decor_index()
        assert AssetLoader._decor_meta is not None

        all_set = set(all_tags) if all_tags else None
        any_set = set(any_tags) if any_tags else None
        none_set = set(none_tags) if none_tags else None
        type_set = set(types) if types else None

        def _keep(m: dict) -> bool:
            t = m["tags"]
            if all_set and not all(s in t for s in all_set):
                return False
            if any_set and not any(s in t for s in any_set):
                return False
            if none_set and any(s in t for s in none_set):
                return False
            if type_set and m["type"] not in type_set:
                return False
            return True

        if with_meta:
            out: dict[str, dict] = {}
            for k, m in AssetLoader._decor_meta.items():
                if _keep(m):
                    out[k] = m
            return out

        out2: dict[str, str] = {}
        for k, m in AssetLoader._decor_meta.items():
            if _keep(m):
                out2[k] = m["name"]
        return out2

    @staticmethod
    def choose_decoration(
        *,
        all_tags: Iterable[str] | None = None,
        any_tags: Iterable[str] | None = None,
        none_tags: Iterable[str] | None = None,
        types: Iterable[str] | None = None,
        rng: random.Random | None = None,
    ) -> str:
        """
        Randomly pick a decoration key (rel_path) filtered by tag/type conditions.

        Args:
            all_tags: Tags that must all be present
            any_tags: Tags where at least one must be present
            none_tags: Tags that must not be present
            types: Decoration types to filter by
            rng: Random number generator
            record_choice: Whether to record this choice in the decoration recorder
            position_context: Context about where this decoration will be placed (on_shelf, on_table, etc.)

        Returns:
            key (rel_path), e.g. "decoration/fan/2" or any flat subfolder under decoration/.
        """
        AssetLoader._ensure_decor_index()
        assert AssetLoader._decor_meta is not None
        rng = rng or random

        candidates = list(
            AssetLoader.list_decorations(
                all_tags=all_tags,
                any_tags=any_tags,
                none_tags=none_tags,
                types=types,
                with_meta=False,
            ).keys()
        )
        if not candidates:
            raise RuntimeError(
                f"No decorations available for filters: all={all_tags}, any={any_tags}, none={none_tags}, types={types}"
            )

        chosen_key = rng.choice(candidates)

        return chosen_key

    @staticmethod
    def get_decoration(key: str) -> tuple[str, str]:
        """
        Return (name, rel_path) for a decoration by key.

        Args:
            key: rel_path under assets root, e.g. "decoration/fan/2".

        Returns:
            tuple (name, key) where:
              - name: Name from info.yml (human-readable)
              - key: the same rel_path passed in (for convenience)
        """
        AssetLoader._ensure_decor_index()
        assert AssetLoader._decor_meta is not None
        try:
            m = AssetLoader._decor_meta[key]
            return m["name"], key
        except KeyError as e:
            raise KeyError(f"Decoration key not found: {key}") from e

    @staticmethod
    def get_decoration_meta(key: str) -> dict:
        """Return full metadata for a decoration key."""
        AssetLoader._ensure_decor_index()
        assert AssetLoader._decor_meta is not None
        try:
            return AssetLoader._decor_meta[key]
        except KeyError as e:
            raise KeyError(f"Decoration key not found: {key}") from e

    # Convenience helpers (tag-based only)
    @staticmethod
    def get_fan(idx: int | None = None) -> str:
        """Return a fan key by index or random tagged selection.

        If idx is provided, try ``.../fan/<idx>`` first.
        """
        AssetLoader._ensure_decor_index()
        assert AssetLoader._decor_meta is not None

        if idx is not None:
            # Most repositories follow ".../fan/<id>" pattern; try it first.
            target = f"decoration/fan/{idx}"
            if target in AssetLoader._decor_meta:
                return target
            # Fall back to tag-based selection with name/id match
            candidates = [
                k
                for k, m in AssetLoader._decor_meta.items()
                if "fan" in m["tags"] and k.split("/")[-1] == str(idx)
            ]
            if candidates:
                return candidates[0]
            raise KeyError(f"Fan id not found: {idx}")

        # Pure tag-based random choice
        keys = [k for k, m in AssetLoader._decor_meta.items() if "fan" in m["tags"]]
        if not keys:
            raise RuntimeError("No fan decorations tagged 'fan'")
        return random.choice(keys)

    @staticmethod
    def get_lamp(idx: int | None = None) -> str:
        """Return a lamp key by index or random tagged selection.

        If idx is provided, try ``.../lamp/<idx>`` first.
        """
        AssetLoader._ensure_decor_index()
        assert AssetLoader._decor_meta is not None

        if idx is not None:
            target = f"decoration/lamp/{idx}"
            if target in AssetLoader._decor_meta:
                return target
            candidates = [
                k
                for k, m in AssetLoader._decor_meta.items()
                if "lamp" in m["tags"] and k.split("/")[-1] == str(idx)
            ]
            if candidates:
                return candidates[0]
            raise KeyError(f"Lamp id not found: {idx}")

        keys = [k for k, m in AssetLoader._decor_meta.items() if "lamp" in m["tags"]]
        if not keys:
            raise RuntimeError("No lamp decorations tagged 'lamp'")
        return random.choice(keys)

    # ------------------------------------------------------------------
    # Tables (keys are rel_path from assets root, e.g. "table/3")
    # ------------------------------------------------------------------

    _tables: list[str] | None = None

    @staticmethod
    def _load_all_tables(root: str | Path) -> list[str]:
        """Return a list of rel_paths for assets_root/table/** with info.yml present."""
        root = Path(root)
        out: list[str] = []
        if not root.exists() or not root.is_dir():
            return out
        base = get_assets_path()
        for dirpath, dirnames, filenames in os.walk(root):
            AssetLoader._prune_hidden_dirs(dirnames)
            dpath = Path(dirpath)
            if "info.yml" in filenames:
                out.append(dpath.relative_to(base).as_posix())
        return out

    @staticmethod
    def list_tables() -> list[str]:
        """Return cached list of table rel_paths."""
        if AssetLoader._tables is None:
            AssetLoader._tables = AssetLoader._load_all_tables(
                get_assets_path() / "table"
            )
        return AssetLoader._tables

    @staticmethod
    def get_table(idx: int | None = None) -> str:
        """Return a specific or random table rel_path.

        ``idx`` is 0-based into the discovered table list.
        """
        tables = AssetLoader.list_tables()
        if not tables:
            raise RuntimeError("No tables found under assets/table")
        if idx is not None:
            if 0 <= idx < len(tables):
                return tables[idx]
            raise IndexError(f"Table index out of range: {idx} (0..{len(tables) - 1})")
        return random.choice(tables)

    # ------------------------------------------------------------------
    # Book sizes
    # ------------------------------------------------------------------

    BOOK_SIZE_L = [
        {"name": "US Letter (8.5 x 11)", "height": .279, "width": .216},
        {"name": "A4", "height": .297, "width": .210},
        {"name": "big 16k", "height": .285, "width": .210},
        {"name": "quarto (9.5 x 12)", "height": .305, "width": .241},
        {"name": "Standard Portrait (8 x 10)", "height": .254, "width": .203},
    ]
    BOOK_SIZE_M = [
        {"name": "US Trade (6 x 9)", "height": .229, "width": .152},
        {"name": "US Digest (5.5 x 8.5)", "height": .216, "width": .140},
        {"name": "Kiku", "height": .220, "width": .150},
        {"name": "B5", "height": .250, "width": .176},
        {"name": "Demy Octavo", "height": .222, "width": .140},
    ]
    BOOK_SIZE_S = [
        {"name": "4.25 x 6.87", "height": .175, "width": .108},
        {"name": "Shi-Roku", "height": .188, "width": .127},
        {"name": "Shinsho", "height": .182, "width": .103},
        {"name": "normal 32k", "height": .185, "width": .130},
    ]
    NUM_BOOK_SIZE_CATEGORIES = 3
    BOOK_THICKNESS = {"large": [.040, .037], "medium": [.025, .020], "small": [.018, .015]}

    @staticmethod
    def generate_book_sizes(
        num_books: int = 10,
        ratio: tuple[int, int, int] = (1, 1, 1),
        *,
        height_upper: float | None = None,
        force_ratio: bool = False,
        force_max_thickness: bool = False,
    ) -> list[dict[str, int | float]]:
        """
        Generate book sizes with optional height filtering and flexible ratio handling.

        Args:
            num_books: total number of books to generate (best effort if force_ratio=False).
            ratio: (large, medium, small) ratio weights.
            height_upper: optional height cap (only keeps sizes with height <= this).
            force_ratio: if True, fail (return empty list) when any category has 0 available
                        after filtering; if False, ignore that category and redistribute
                        counts among remaining categories proportionally.
            force_max_thickness: if True, always pick the thickest value in each category.

        Returns:
            Shuffled list of {"name", "height", "width", "thickness"} dicts.
        """
        if num_books <= 0:
            raise ValueError("num_books must be positive")
        if any(r < 0 for r in ratio) or sum(ratio) <= 0:
            raise ValueError("ratio values must be non-negative and sum to > 0")

        size_pools = {
            "large": AssetLoader.BOOK_SIZE_L,
            "medium": AssetLoader.BOOK_SIZE_M,
            "small": AssetLoader.BOOK_SIZE_S,
        }
        thick_pools = AssetLoader.BOOK_THICKNESS

        # --- step 1: filter by height_upper
        eligible = {}
        for key, pool in size_pools.items():
            if height_upper is not None:
                eligible[key] = [s for s in pool if s["height"] <= height_upper]
            else:
                eligible[key] = list(pool)

        # --- step 2: handle empty categories
        if force_ratio and any(len(v) == 0 for v in eligible.values()):
            # ratio must be strictly respected → fail early
            return []

        # drop empty categories if force_ratio is False
        categories = [k for k in ("large", "medium", "small") if len(eligible[k]) > 0]
        if not categories:
            return []  # nothing left after filtering

        # adjust ratio weights only for remaining categories
        ratio_map = dict(zip(("large", "medium", "small"), ratio))
        filtered_ratios = [ratio_map[k] for k in categories]
        total_ratio = float(sum(filtered_ratios))

        counts = [int(num_books * r / total_ratio) for r in filtered_ratios]
        remainder = num_books - sum(counts)

        # distribute remainder by fractional parts
        raw_counts = [num_books * r / total_ratio for r in filtered_ratios]
        frac_with_index = sorted(
            [(i, raw_counts[i] - counts[i]) for i in range(len(categories))],
            key=lambda x: -x[1],
        )
        for i in range(remainder):
            counts[frac_with_index[i][0]] += 1

        # --- step 3: sample
        result: list[dict[str, int | float]] = []
        for idx, count in enumerate(counts):
            key = categories[idx]
            pool_sizes = eligible[key]
            pool_thick = thick_pools[key]

            if not pool_sizes:
                continue

            for _ in range(count):
                size = random.choice(pool_sizes)
                thickness = (
                    float(max(pool_thick))
                    if force_max_thickness
                    else float(random.choice(pool_thick))
                )
                result.append(
                    {
                        "name": size["name"],
                        "height": float(size["height"]),
                        "width": float(size["width"]),
                        "thickness": thickness,
                    }
                )

        random.shuffle(result)
        return result


    @staticmethod
    def classify_book_size(
        height: float, width: float, thickness: float
    ) -> Literal["large", "medium", "small"]:
        """Coarse classification by (height, width)."""
        if height > 0.25 and width > 0.2:
            return "large"
        elif height > 0.2 and width > 0.1:
            return "medium"
        else:
            return "small"
