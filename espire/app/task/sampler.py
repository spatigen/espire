"""Task sampling pipeline for template-backed scenes and quotas."""

import copy
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from espire.app.task.semantic.parsing import TaskInstance
from espire.app.task.utils import build_task_key, build_task_uid
from espire.data.templates import loader as template_loader
from espire.simulation.env.core.env import get_current_env
from espire.utils.path import (
    get_assets_path,
)
from espire.utils.logger import get_logger
from espire.app.task.generator import TaskGenerator, save_camera_view

LOGGER = get_logger(__name__)


# ===============================================================
# Constants (template pipeline)
# ===============================================================

CACHE_DIR = Path("generated/collect_cache_newtemplates")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SCENE_META_FILE = CACHE_DIR / "scene_meta.json"
CATEGORY_USAGE_FILENAME = "_scene_category_usage.json"

DEBUG = False
DEBUG_DIR = Path("debug/task_view_newtemplates")
DEBUG_DIR.mkdir(parents=True, exist_ok=True)

TEMPLATE_ROOT = Path("espire/data/templates")
CONSTANT_FILE = TEMPLATE_ROOT / "constants.yaml"

PICK_CATEGORIES = ("less", "medium", "more")
PLACE_CATEGORIES = ("one_third", "two_third", "full")


# ===============================================================
# Helpers
# ===============================================================


def collect_yaml_files(root: Path) -> list[Path]:
    """Recursively collect YAML files under a directory."""
    return sorted(p for p in root.rglob("*.yaml") if p.is_file())


def atomic_write_json(path: Path, data: dict):
    """Write JSON with a temporary file to avoid partial writes."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _resolve_action_key(cfg: dict) -> str:
    """Infer the action key from manipulation metadata and params."""
    action_pid = cfg.get("manipulation_info", {}).get("action_type")
    if not action_pid:
        return "unknown"
    pspec = (cfg.get("params") or {}).get(action_pid, {})
    key = pspec.get("key", action_pid)
    if isinstance(key, list):
        key = key[0] if key else action_pid
    return str(key)


def _leaf_key_from_source(template_root: Path, source_path: str | None) -> str:
    """Derive a leaf grouping key from a template's source path."""
    if not source_path:
        return "unknown"
    try:
        rel = Path(source_path).relative_to(template_root)
        return rel.parent.as_posix() or rel.stem
    except Exception:
        return Path(source_path).parent.as_posix()


@dataclass
class TemplateVariant:
    """Resolved template variant from the template loader."""

    id: str
    leaf_key: str
    action_key: str
    label: str
    config: dict
    source_path: str | None = None


# ===============================================================
# Task Collector
# ===============================================================


class TaskSampler:
    """Generate tasks for the template pipeline with caching and quotas."""

    def __init__(
        self,
        scene_root: Path,
        task_root: Path,
        num_per_family: int = 20,
        max_trials_per_scene: int = 3,
        max_scenes_per_family_attempt: int = 10,
        max_failed_scenes_per_pick: int = 3,
        per_scene_task_limit: int | None = 3,
        retry_failed_scenes: bool = False,
        max_failures_per_scene: int = 5,
        total_task_limit: int | None = None,
        place_grasp_setup: str = "set",
        start_index: int | None = None,
    ):
        """
        Configure task generation limits, sources, and cached metadata.

        Args:
            scene_root: Root directory containing scene YAMLs to sample from.
            task_root: Output directory for generated task YAMLs.
            num_per_family: Target number of tasks per template family (variant).
            max_trials_per_scene: Max generation retries per scene before moving on.
            max_scenes_per_family_attempt: Max scenes to try for a family in one pass;
                if no task is generated, defer the family and sample others.
            max_failed_scenes_per_pick: Per-scene failure cap; scenes with fail count
                >= this are skipped when retry_failed_scenes is False.
            per_scene_task_limit: Max successful tasks per family on a single scene;
                None means no per-scene cap.
            retry_failed_scenes: If True, allow revisiting scenes that failed before;
                if False, respect max_failed_scenes_per_pick to skip them.
            max_failures_per_scene: Unused by sampler; kept for compatibility.
            total_task_limit: Global cap on total generated tasks across all families;
                None means unbounded.
            place_grasp_setup: Strategy to obtain grasped book before place tasks.
            start_index: Minimum numeric filename index for new tasks in each variant dir.
        """
        self.scene_root = Path(scene_root)
        self.task_root = Path(task_root)
        self.category_usage_path = self.task_root / CATEGORY_USAGE_FILENAME
        # Per template family (template + core_param choice) target count
        self.num_per_family = num_per_family
        self.max_trials_per_scene = max_trials_per_scene
        self.max_scenes_per_family_attempt = max(1, max_scenes_per_family_attempt)
        self.max_failed_scenes_per_pick = max(1, max_failed_scenes_per_pick)
        self.per_scene_task_limit = per_scene_task_limit
        self.retry_failed_scenes = retry_failed_scenes
        self.max_failures_per_scene = max(1, max_failures_per_scene)
        # Global ceiling across all families; None means unbounded.
        self.total_task_limit = total_task_limit
        if start_index is not None and start_index < 0:
            LOGGER.warning("start_index < 0; clamping to 0.")
            start_index = 0
        self.start_index = start_index

        LOGGER.info("Loading scene list ...")
        self.scene_files = collect_yaml_files(self.scene_root)
        random.shuffle(self.scene_files)

        LOGGER.info("Loading template variants via template loader ...")
        self.constant_values = self._load_constants()
        self.template_variants = self._load_template_variants()

        self.scene_meta = self._load_all_scene_meta()
        self.scene_categories = self._build_scene_category_index()
        self.category_usage = self._load_category_usage()
        self.generator = TaskGenerator(
            constant_map=self.constant_values,
            scene_root=self.scene_root,
            place_grasp_setup=place_grasp_setup,
        )

    # -----------------------------------------------------------
    def _load_template_variants(self) -> list[TemplateVariant]:
        """Load and flatten template variants from the template directory."""
        task_files = []
        for sub in ("pick", "place"):
            subdir = TEMPLATE_ROOT / sub
            if subdir.exists():
                task_files.extend(sorted(p.as_posix() for p in subdir.rglob("*.yaml")))

        index = template_loader.build_task_index(task_files, CONSTANT_FILE.as_posix())
        variants: list[TemplateVariant] = []
        for vid, cfg in index.items():
            cfg = copy.deepcopy(cfg)
            source_info = cfg.pop("source_info", {}) or {}
            core_key = source_info.get("core_key")
            label = source_info.get("template_path", vid)
            if core_key is not None:
                label = f"{label}::{core_key}"
            leaf_key = _leaf_key_from_source(TEMPLATE_ROOT, source_info.get("template_path"))
            action_key = _resolve_action_key(cfg)
            variants.append(
                TemplateVariant(
                    id=vid,
                    leaf_key=leaf_key,
                    action_key=action_key,
                    label=label,
                    config=cfg,
                    source_path=source_info.get("template_path"),
                )
            )
        LOGGER.info("Loaded %d template variants.", len(variants))
        return variants

    def _load_constants(self) -> dict[str, list[str]]:
        """Load constant values from the shared constants file."""
        const_raw = yaml.safe_load(CONSTANT_FILE.read_text())
        const_map: dict[str, list[str]] = {}
        for name, spec in (const_raw or {}).items():
            if isinstance(spec, dict) and "value" in spec and isinstance(
                spec["value"], list
            ):
                const_map[str(name)] = [str(v) for v in spec["value"]]
        return const_map

    # -----------------------------------------------------------
    def _load_all_scene_meta(self) -> dict[str, dict]:
        """Load scene metadata, refreshing only changed files (based on mtime)."""
        cached_meta = {}
        cached_mtime = {}

        if SCENE_META_FILE.exists():
            try:
                with open(SCENE_META_FILE, "r") as f:
                    cached_meta = json.load(f)
                if "_mtime" in cached_meta:
                    cached_mtime = cached_meta.pop("_mtime")
            except Exception:
                LOGGER.warning("Scene meta cache corrupted, rebuilding from scratch.")
                cached_meta = {}
                cached_mtime = {}

        new_meta = {}
        new_mtime = {}

        for scene in self.scene_files:
            scene_path = str(scene)
            try:
                mtime = os.path.getmtime(scene)
                if scene_path in cached_meta and cached_mtime.get(scene_path) == mtime:
                    new_meta[scene_path] = cached_meta[scene_path]
                else:
                    with open(scene, "r") as f:
                        new_meta[scene_path] = yaml.safe_load(f) or {}
                new_mtime[scene_path] = mtime
            except Exception as e:
                LOGGER.warning("Failed to load scene %s: %s", scene, e)

        new_meta["_mtime"] = new_mtime
        atomic_write_json(SCENE_META_FILE, new_meta)

        return new_meta

    # -----------------------------------------------------------
    def _scene_key(self, scene_path: Path | str) -> str:
        return str(Path(scene_path))

    def _extract_pick_category(self, scene_data: dict) -> str | None:
        meta = scene_data.get("meta") if isinstance(scene_data, dict) else None
        category_id = None
        if isinstance(meta, dict):
            hashdict = meta.get("hashdict")
            if isinstance(hashdict, dict):
                category_id = hashdict.get("category_id")
            if category_id is None:
                category_id = meta.get("category_id")
        if category_id is None:
            category_id = scene_data.get("category_id") if isinstance(scene_data, dict) else None
        if category_id:
            match = re.search(r"PICK:([^|]+)", str(category_id))
            if match:
                key = match.group(1).strip().lower()
                if key in PICK_CATEGORIES:
                    return key
        return None

    def _extract_place_category(self, scene_data: dict) -> str | None:
        meta = scene_data.get("meta") if isinstance(scene_data, dict) else None
        stage_info = None
        if isinstance(meta, dict):
            hashdict = meta.get("hashdict")
            if isinstance(hashdict, dict):
                stage_info = hashdict.get("stage_info")
            if stage_info is None:
                stage_info = meta.get("stage_info")
        if stage_info is None and isinstance(scene_data, dict):
            stage_info = scene_data.get("stage_info")
        if isinstance(stage_info, dict):
            choice = stage_info.get("ShelfPlacementStage")
            if isinstance(choice, str):
                key = choice.strip().lower()
                if key in PLACE_CATEGORIES:
                    return key
            for val in stage_info.values():
                if isinstance(val, str):
                    key = val.strip().lower()
                    if key in PLACE_CATEGORIES:
                        return key
        return None

    def _build_scene_category_index(self) -> dict[str, dict[str, str]]:
        categories: dict[str, dict[str, str]] = {}
        for scene_path, scene_data in self.scene_meta.items():
            if scene_path == "_mtime" or not isinstance(scene_data, dict):
                continue
            pick_cat = self._extract_pick_category(scene_data)
            place_cat = self._extract_place_category(scene_data)
            if pick_cat or place_cat:
                categories[scene_path] = {
                    "pick": pick_cat or "",
                    "place": place_cat or "",
                }
        return categories

    def _empty_category_usage(self) -> dict[str, dict[str, int]]:
        return {
            "pick": {k: 0 for k in PICK_CATEGORIES},
            "place": {k: 0 for k in PLACE_CATEGORIES},
            "unknown": {"pick": 0, "place": 0},
        }

    def _normalize_category_usage(
        self, usage: dict[str, dict[str, int]] | None
    ) -> dict[str, dict[str, int]]:
        base = self._empty_category_usage()
        if not isinstance(usage, dict):
            return base
        for action in ("pick", "place"):
            if isinstance(usage.get(action), dict):
                for key in base[action]:
                    if key in usage[action]:
                        base[action][key] = int(usage[action][key])
        unknown = usage.get("unknown")
        if isinstance(unknown, dict):
            for action in ("pick", "place"):
                if action in unknown:
                    base["unknown"][action] = int(unknown[action])
        return base

    def _task_yaml_paths(self) -> list[Path]:
        if not self.task_root.exists():
            return []
        return [
            p
            for p in self.task_root.rglob("*.yaml")
            if p.is_file() and not p.name.startswith("_")
        ]

    def _task_file_stats(self, paths: list[Path]) -> tuple[int, int]:
        count = len(paths)
        latest_mtime_ns = 0
        for path in paths:
            try:
                latest_mtime_ns = max(latest_mtime_ns, path.stat().st_mtime_ns)
            except OSError:
                continue
        return count, latest_mtime_ns

    def _load_category_usage_cache(self) -> dict | None:
        if not self.category_usage_path.exists():
            return None
        try:
            with self.category_usage_path.open("r") as f:
                return json.load(f)
        except Exception:
            LOGGER.warning(
                "Failed to load category usage cache: %s", self.category_usage_path
            )
            return None

    def _save_category_usage_cache(
        self,
        usage: dict[str, dict[str, int]],
        *,
        task_file_count: int,
        task_latest_mtime_ns: int,
    ) -> None:
        payload = {
            "task_file_count": task_file_count,
            "task_latest_mtime_ns": task_latest_mtime_ns,
            "usage": usage,
        }
        self.category_usage_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.category_usage_path, payload)

    def _load_category_usage(self) -> dict[str, dict[str, int]]:
        paths = self._task_yaml_paths()
        task_file_count, task_latest_mtime_ns = self._task_file_stats(paths)
        cached = self._load_category_usage_cache()

        usage = None
        if isinstance(cached, dict):
            cached_count = cached.get("task_file_count")
            cached_mtime = cached.get("task_latest_mtime_ns")
            if cached_count == task_file_count and cached_mtime == task_latest_mtime_ns:
                cached_usage = cached.get("usage")
                if isinstance(cached_usage, dict):
                    usage = self._normalize_category_usage(cached_usage)

        if usage is None:
            usage = self._compute_category_usage_from_tasks(paths)
            self._save_category_usage_cache(
                usage,
                task_file_count=task_file_count,
                task_latest_mtime_ns=task_latest_mtime_ns,
            )

        self._task_file_count = task_file_count
        self._task_latest_mtime_ns = task_latest_mtime_ns
        self._log_category_usage(usage)
        return usage

    def _compute_category_usage_from_tasks(
        self, paths: list[Path]
    ) -> dict[str, dict[str, int]]:
        usage = self._empty_category_usage()
        for path in paths:
            try:
                data = yaml.safe_load(path.read_text()) or {}
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            action_key = str(data.get("action_key") or "").lower()
            if action_key not in ("pick", "place"):
                continue
            scene_rel = data.get("scene")
            if not scene_rel:
                continue
            scene_key = self._scene_key(self.scene_root / scene_rel)
            scene_cats = self.scene_categories.get(scene_key)
            if scene_cats is None:
                alt_key = self._scene_key(scene_rel)
                scene_cats = self.scene_categories.get(alt_key)
            if not scene_cats:
                usage["unknown"][action_key] += 1
                continue
            cat = scene_cats.get(action_key)
            if cat in usage[action_key]:
                usage[action_key][cat] += 1
            else:
                usage["unknown"][action_key] += 1
        return usage

    def _log_category_usage(self, usage: dict[str, dict[str, int]]) -> None:
        def _format(action: str, keys: tuple[str, ...]) -> str:
            total = sum(int(usage.get(action, {}).get(k, 0)) for k in keys)
            parts = []
            for k in keys:
                count = int(usage.get(action, {}).get(k, 0))
                ratio = (count / total * 100.0) if total > 0 else 0.0
                parts.append(f"{k}={count} ({ratio:.1f}%)")
            unknown = int(usage.get("unknown", {}).get(action, 0))
            if unknown:
                parts.append(f"unknown={unknown}")
            return f"{action} total={total}, " + ", ".join(parts)

        LOGGER.info("Scene usage distribution: %s", _format("pick", PICK_CATEGORIES))
        LOGGER.info("Scene usage distribution: %s", _format("place", PLACE_CATEGORIES))

    def _scene_category_for_action(self, scene_path: Path, action_key: str) -> str | None:
        scene_key = self._scene_key(scene_path)
        scene_cats = self.scene_categories.get(scene_key)
        if not scene_cats:
            return None
        action = action_key.lower()
        key = scene_cats.get(action) if action in ("pick", "place") else None
        return key or None

    def _category_weight(self, scene_path: Path, action_key: str | None) -> float:
        if not action_key:
            return 1.0
        action = action_key.lower()
        if action not in ("pick", "place"):
            return 1.0
        cat = self._scene_category_for_action(scene_path, action)
        if not cat:
            return 1.0
        count = int(self.category_usage.get(action, {}).get(cat, 0))
        return 1.0 / (count + 1)

    def _bump_category_usage(
        self, scene_path: Path, action_key: str | None, task_path: Path | None = None
    ) -> None:
        if not action_key:
            return
        action = action_key.lower()
        if action not in ("pick", "place"):
            return
        cat = self._scene_category_for_action(scene_path, action)
        if cat and cat in self.category_usage.get(action, {}):
            self.category_usage[action][cat] += 1
        else:
            self.category_usage["unknown"][action] += 1
        self._task_file_count += 1
        if task_path is not None:
            try:
                self._task_latest_mtime_ns = max(
                    self._task_latest_mtime_ns, task_path.stat().st_mtime_ns
                )
            except OSError:
                pass
        self._save_category_usage_cache(
            self.category_usage,
            task_file_count=self._task_file_count,
            task_latest_mtime_ns=self._task_latest_mtime_ns,
        )

    # -----------------------------------------------------------
    def _scene_satisfies_requirements(self, scene_path: Path, variant: TemplateVariant) -> bool:
        """Match template scene requirements against cached scene tags.

        Missing tags are treated as False.
        """
        reqs = variant.config.get("scene_requirements")
        if isinstance(reqs, str):
            reqs = [reqs]
        if reqs is not None and not isinstance(reqs, (list, tuple, set)):
            return True
        if not reqs:
            return True

        meta = self.scene_meta.get(str(scene_path), {}) if isinstance(scene_path, (str, Path)) else {}
        tags = {}
        if isinstance(meta, dict):
            tags = (meta.get("meta") or {}).get("tags") or {}
            if not isinstance(tags, dict):
                tags = {}

        for req in reqs:
            if not tags.get(req, False):
                return False
        return True

    # -----------------------------------------------------------
    def _precheck_scene_with_variant(
        self, scene_path: Path, variant: TemplateVariant
    ) -> bool:
        """Filter scenes by lightweight template attributes before generation.

        This adapts the old cached-scene filter and adds directed/undirected checks.
        """
        if not self._scene_satisfies_requirements(scene_path, variant):
            return False

        template_str = variant.label.lower()

        if "viewer" in template_str:
            return True

        is_pick = "pick" in template_str
        is_place = "place" in template_str
        is_near = "near" in template_str
        is_distant = "distant" in template_str
        need_directed = "intrinsic" in template_str
        need_undirected = "relative" in template_str or "absolute" in template_str

        if is_pick and is_near:
            target_key = "on_table_deco"
        elif is_pick and is_distant:
            target_key = "table_back_deco"
        elif is_place and is_near:
            target_key = "on_shelf_deco"
        elif is_place and is_distant:
            target_key = "shelf_aside_deco"
        else:
            return True

        s_key = str(scene_path)
        meta = self.scene_meta.get(s_key, {})
        if not meta or "decorations" not in meta:
            return False

        decos = meta["decorations"]

        def _get_directed_flag(deco):
            """Read the Directed flag from a decoration's info.yml."""
            deco_cfg_path = get_assets_path() / deco["directory"] / "info.yml"
            if not deco_cfg_path.is_file():
                raise RuntimeError(f"Failed to find {deco_cfg_path}")
            with deco_cfg_path.open("r") as f:
                deco_cfg = yaml.safe_load(f)
            if isinstance(deco_cfg, dict):
                if "Directed" in deco_cfg.get("Deco", {}):
                    return bool(deco_cfg["Deco"]["Directed"])
                else:
                    raise RuntimeError(f"Failed to find 'Directed' in {deco_cfg_path}")
            return None

        for deco_key, deco in decos.items():
            if deco_key.startswith(target_key):
                directed_flag = _get_directed_flag(deco)
                if directed_flag is None:
                    continue
                if need_directed and directed_flag:
                    return True
                if need_undirected and not directed_flag:
                    return True
                if not need_directed and not need_undirected:
                    return True

        if is_place and is_near and need_undirected:
            return True

        return False

    # -----------------------------------------------------------
    def _candidate_variants_for_scene(
        self, variants: list[TemplateVariant], scene_path: Path
    ) -> list[TemplateVariant]:
        """Filter variants that are eligible for a specific scene."""
        return [v for v in variants if self._precheck_scene_with_variant(scene_path, v)]

    # -----------------------------------------------------------
    def _leaf_categories_under_class(self, class_rel: str) -> dict[str, list[TemplateVariant]]:
        """Group variants by leaf key under a top-level class."""
        buckets: dict[str, list[TemplateVariant]] = {}
        for v in self.template_variants:
            if not v.leaf_key.startswith(class_rel):
                continue
            buckets.setdefault(v.leaf_key, []).append(v)
        return buckets

    # -----------------------------------------------------------
    def _count_existing_for_variant(self, variant_dir: Path, variant_id: str) -> int:
        """Count how many task files under a leaf came from one variant.

        This uses ``template_id`` inside each YAML to separate core-param splits.
        """
        if not variant_dir.exists():
            return 0

        count = 0
        for path in variant_dir.glob("*.yaml"):
            try:
                with open(path, "r") as f:
                    data = yaml.safe_load(f)
                if isinstance(data, dict) and data.get("template_id") == variant_id:
                    count += 1
            except Exception:
                LOGGER.debug("Skip corrupted task file when counting: %s", path)
                continue
        return count

    # -----------------------------------------------------------
    @staticmethod
    def _sanitize_dir_name(name: str) -> str:
        """Make a safe directory name from a variant family.

        Keep alnum/._+- and replace others with ``_``.
        """
        safe = re.sub(r"[^A-Za-z0-9._+\\-]+", "_", name)
        return safe or "unknown"

    def _variant_dir(self, leaf_key: str, variant: TemplateVariant) -> Path:
        """Return the directory where tasks for a variant family are stored."""
        return self.task_root / leaf_key / self._sanitize_dir_name(variant.id)

    @staticmethod
    def _next_index_in_variant_dir(variant_dir: Path) -> int:
        """Return the next numeric filename index within a variant directory."""
        max_idx = -1
        if variant_dir.exists():
            for path in variant_dir.glob("*.yaml"):
                try:
                    max_idx = max(max_idx, int(path.stem))
                except ValueError:
                    continue
        return max_idx + 1

    def _resolve_next_index(self, variant_dir: Path) -> int:
        """Resolve the starting index for new tasks in a variant directory."""
        next_index = self._next_index_in_variant_dir(variant_dir)
        if self.start_index is None:
            return next_index
        return max(next_index, self.start_index)

    def _scene_usage_path(self, variant_dir: Path) -> Path:
        """Return the cache path that tracks scene success/failure/attempt counts."""
        return variant_dir / "_scene_usage.json"

    @staticmethod
    def _normalize_scene_usage_entry(entry: dict | None) -> dict[str, int]:
        if not isinstance(entry, dict):
            return {"success": 0, "fail": 0, "attempts": 0}
        success = int(entry.get("success", 0))
        fail = int(entry.get("fail", 0))
        attempts_raw = entry.get("attempts")
        if attempts_raw is None:
            attempts = success + fail
        else:
            try:
                attempts = int(attempts_raw)
            except (TypeError, ValueError):
                attempts = success + fail
        if attempts < success + fail:
            attempts = success + fail
        return {"success": success, "fail": fail, "attempts": attempts}

    def _load_scene_usage(self, cache_path: Path) -> dict[str, dict[str, int]]:
        """Load cached scene usage stats for a variant directory."""
        if not cache_path.exists():
            return {}
        try:
            with cache_path.open("r") as f:
                data = json.load(f) or {}
            if isinstance(data, dict):
                return {
                    k: self._normalize_scene_usage_entry(v) for k, v in data.items()
                }
        except Exception:
            LOGGER.warning("Failed to load scene usage cache: %s", cache_path)
        return {}

    def _reconcile_scene_usage_from_tasks(
        self, variant_dir: Path, scene_usage: dict[str, dict[str, int]], variant_id: str
    ) -> dict[str, dict[str, int]]:
        """Ensure success counts match actual generated tasks in a variant dir.

        This does not reset failure counts.
        """
        success_counts: dict[str, int] = {}
        if variant_dir.exists():
            for path in variant_dir.glob("*.yaml"):
                if path.name.startswith("_"):
                    continue
                try:
                    data = yaml.safe_load(path.read_text()) or {}
                    if data.get("template_id") != variant_id:
                        continue
                    scene_name = data.get("scene")
                    if scene_name:
                        success_counts[str(scene_name)] = success_counts.get(str(scene_name), 0) + 1
                except Exception:
                    LOGGER.debug("Skip counting scene for task file: %s", path)
                    continue

        for scene_name, count in success_counts.items():
            entry = scene_usage.setdefault(scene_name, {"success": 0, "fail": 0, "attempts": 0})
            if "attempts" not in entry:
                entry["attempts"] = int(entry.get("success", 0)) + int(entry.get("fail", 0))
            entry["success"] = count
            if entry["attempts"] < entry["success"] + entry["fail"]:
                entry["attempts"] = entry["success"] + entry["fail"]
        for scene_name, entry in list(scene_usage.items()):
            scene_usage[scene_name] = self._normalize_scene_usage_entry(entry)
        return scene_usage

    def _save_scene_usage(self, cache_path: Path, usage: dict[str, dict[str, int]]):
        """Persist scene usage statistics to disk."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cache_path, usage)

    @staticmethod
    def _scene_attempts(info: dict) -> int:
        if not isinstance(info, dict):
            return 0
        attempts = info.get("attempts")
        if attempts is None:
            return int(info.get("success", 0)) + int(info.get("fail", 0))
        try:
            attempts_int = int(attempts)
        except (TypeError, ValueError):
            attempts_int = int(info.get("success", 0)) + int(info.get("fail", 0))
        success_fail = int(info.get("success", 0)) + int(info.get("fail", 0))
        return max(attempts_int, success_fail)

    def _scene_attempt_weight(self, attempts: int) -> float:
        return 1.0 / ((attempts + 1) ** 2)

    def _weighted_scene_order(
        self,
        scenes: list[Path],
        scene_usage: dict[str, dict[str, int]],
        last_scene: str | None,
        action_key: str | None = None,
    ) -> list[Path]:
        if not scenes:
            return []

        pool = scenes
        deferred = None
        if last_scene and len(scenes) > 1:
            pool = [s for s in scenes if str(s) != last_scene]
            if len(pool) < len(scenes):
                for scene in scenes:
                    if str(scene) == last_scene:
                        deferred = scene
                        break

        def _sample_key(scene_path: Path) -> float:
            info = scene_usage.get(str(scene_path), {})
            attempts = self._scene_attempts(info)
            weight = max(self._scene_attempt_weight(attempts), 1e-6)
            weight *= self._category_weight(scene_path, action_key)
            weight = max(weight, 1e-9)
            u = max(random.random(), 1e-12)
            return -math.log(u) / weight

        ordered = sorted(pool, key=_sample_key)
        if deferred is not None:
            ordered.append(deferred)
        return ordered

    def _eligible_scenes_for_variant(
        self, scene_usage: dict[str, dict[str, int]]
    ) -> list[Path]:
        """Return scenes still eligible under per-scene and retry limits."""
        eligible: list[Path] = []
        for scene_path in self.scene_files:  # already shuffled earlier
            info = scene_usage.get(str(scene_path), {})
            success_count = int(info.get("success", 0)) if isinstance(info, dict) else 0
            fail_count = int(info.get("fail", 0)) if isinstance(info, dict) else 0

            if self.per_scene_task_limit is not None and success_count >= self.per_scene_task_limit:
                continue
            if not self.retry_failed_scenes and fail_count >= self.max_failed_scenes_per_pick:
                continue

            eligible.append(scene_path)
        return eligible

    # -----------------------------------------------------------
    def _variant_weight(self, existing_count: int) -> float:
        """Return inverse-count weight for variant sampling.

        This keeps sampling random while prioritizing families with fewer tasks.
        """
        if existing_count >= self.num_per_family:
            return 0.0
        return 1.0 / (existing_count + 1)

    def _pick_variant_weighted(self, candidates: list[dict]) -> dict | None:
        """Pick a variant entry based on existing counts.

        Each candidate dict should contain an ``existing`` key.
        """
        weights = [self._variant_weight(c["existing"]) for c in candidates]
        total = sum(weights)
        if total <= 0:
            return None
        return random.choices(candidates, weights=weights, k=1)[0]

    # -----------------------------------------------------------
    def run(self, target_class: str):
        """Run task generation for one top-level class.

        ``target_class`` must be ``pick`` or ``place``.
        """
        # Pseudocode for sampling flow (random-first with hard caps):
        # 1) Bucket variants by leaf; for each variant, load existing counts and scene usage.
        # 2) Loop until no candidates:
        #    a) If global total cap reached -> stop.
        #    b) Build candidate list: keep families under per-family cap AND with at least
        #       one eligible scene (per-scene cap + tag filter + retry policy).
        #    c) Assign weight = 1/(existing+1); sample one family by weight to stay random
        #       but bias toward families with fewer tasks.
        #    d) Shuffle that family's eligible scenes and try each:
        #       - While scene/family/global budgets remain, sample tasks repeatedly on
        #         that scene; only retry the same task when the failure is pre-grasp.
        #       - On success, save YAML and update counts; on non-retryable failure,
        #         mark scene fail (respect retry flag) and move on.
        #    e) If a family exhausts scenes or hits its cap, mark disabled.
        # 3) Exit when no families can generate or global cap is hit.
        leaf_buckets = self._leaf_categories_under_class(target_class)
        if not leaf_buckets:
            LOGGER.warning("No variants under class: %s", target_class)
            return

        total_generated = 0
        variant_entries: list[dict] = []
        for leaf_key, variants in leaf_buckets.items():
            for variant in variants:
                variant_dir = self._variant_dir(leaf_key, variant)
                os.makedirs(variant_dir, exist_ok=True)

                existing_variant = self._count_existing_for_variant(
                    variant_dir, variant.id
                )
                total_generated += existing_variant
                next_index = self._resolve_next_index(variant_dir)
                scene_usage_path = self._scene_usage_path(variant_dir)
                scene_usage = self._load_scene_usage(scene_usage_path)
                scene_usage = self._reconcile_scene_usage_from_tasks(
                    variant_dir, scene_usage, variant.id
                )
                self._save_scene_usage(scene_usage_path, scene_usage)
                LOGGER.info(
                    "[leaf=%s template_id=%s] existing=%d need=%d",
                    leaf_key,
                    variant.id,
                    existing_variant,
                    self.num_per_family,
                )
                variant_entries.append(
                    {
                        "leaf_key": leaf_key,
                        "variant": variant,
                        "variant_dir": variant_dir,
                        "existing": existing_variant,
                        "next_index": next_index,
                        "disabled": existing_variant >= self.num_per_family,
                        "cooldown": 0,
                        "last_scene": None,
                        "scene_usage": scene_usage,
                        "scene_usage_path": scene_usage_path,
                    }
                )

        LOGGER.info(
            "Initialized %s sampler with %d existing tasks across %d families.",
            target_class,
            total_generated,
            len(variant_entries),
        )

        stop_generation = False
        while not stop_generation:
            if self.total_task_limit is not None and total_generated >= self.total_task_limit:
                LOGGER.info(
                    "Reached total task limit (%d); stopping generation.",
                    self.total_task_limit,
                )
                break

            candidates: list[dict] = []
            for entry in variant_entries:
                if entry["disabled"]:
                    continue
                if entry.get("cooldown", 0) > 0:
                    entry["cooldown"] -= 1
                    continue
                if entry["existing"] >= self.num_per_family:
                    entry["disabled"] = True
                    continue

                # First determine eligible scenes for this family before sampling.
                available_scenes = [
                    scene_path
                    for scene_path in self._eligible_scenes_for_variant(entry["scene_usage"])
                    if self._precheck_scene_with_variant(scene_path, entry["variant"])
                ]
                # Shuffle each pass so scene order doesn't get stuck across iterations.
                random.shuffle(available_scenes)
                if not available_scenes:
                    entry["disabled"] = True
                    continue

                weight = self._variant_weight(entry["existing"])
                if weight <= 0:
                    entry["disabled"] = True
                    continue

                candidates.append(
                    {
                        "entry": entry,
                        "eligible_scenes": available_scenes,
                        "weight": weight,
                    }
                )

            if not candidates:
                LOGGER.info("No candidate families/scenes left to sample.")
                break

            chosen = random.choices(
                candidates, weights=[c["weight"] for c in candidates], k=1
            )[0]

            entry = chosen["entry"]
            leaf_key = entry["leaf_key"]
            variant = entry["variant"]
            variant_dir = entry["variant_dir"]
            scene_usage = entry["scene_usage"]
            scene_usage_path = entry["scene_usage_path"]

            available_scenes = chosen["eligible_scenes"]
            attempt_scenes = self._weighted_scene_order(
                available_scenes,
                scene_usage,
                last_scene=entry.get("last_scene"),
                action_key=variant.action_key,
            )[: self.max_scenes_per_family_attempt]
            if not attempt_scenes:
                entry["disabled"] = True
                continue

            success = False
            for scene_path in attempt_scenes:
                entry["last_scene"] = str(scene_path)
                if self.total_task_limit is not None and total_generated >= self.total_task_limit:
                    stop_generation = True
                    break

                info = scene_usage.setdefault(
                    str(scene_path), {"success": 0, "fail": 0, "attempts": 0}
                )
                if "attempts" not in info:
                    info["attempts"] = int(info.get("success", 0)) + int(info.get("fail", 0))
                while True:
                    if self.total_task_limit is not None and total_generated >= self.total_task_limit:
                        stop_generation = True
                        break

                    per_scene_remaining = (
                        (self.per_scene_task_limit - info.get("success", 0))
                        if self.per_scene_task_limit is not None
                        else self.num_per_family
                    )
                    family_remaining = self.num_per_family - entry["existing"]
                    total_remaining = (
                        self.total_task_limit - total_generated
                        if self.total_task_limit is not None
                        else self.num_per_family
                    )
                    if per_scene_remaining <= 0 or family_remaining <= 0 or total_remaining <= 0:
                        break

                    retry_budget = max(1, self.max_trials_per_scene)
                    task: TaskInstance | None = None
                    retryable_fail = False
                    for trial in range(retry_budget):
                        LOGGER.info(
                            "Try leaf=%s scene=%s variant=%s trial=%d",
                            leaf_key,
                            scene_path,
                            variant.id,
                            trial,
                        )
                        info["attempts"] = info.get("attempts", 0) + 1
                        task, retryable = self.generator.generate_for_scene(scene_path, variant)
                        if task is not None:
                            break
                        retryable_fail = retryable
                        if not retryable:
                            break

                    if task is None:
                        if retryable_fail:
                            self._save_scene_usage(scene_usage_path, scene_usage)
                            break
                        info["fail"] = info.get("fail", 0) + 1
                        self._save_scene_usage(scene_usage_path, scene_usage)
                        break

                    out_index = int(entry["next_index"])
                    out_path = variant_dir / f"{out_index:05d}.yaml"
                    scene_rel_str = str(scene_path.relative_to(self.scene_root))
                    template_key = task.template_id or variant.id
                    task.task_key = build_task_key(
                        template_id=template_key,
                        task_num=out_index,
                        scene_ref=scene_rel_str,
                    )
                    task.uid = build_task_uid(task.task_key)
                    task.to_yaml(out_path, scene_rel_path=scene_rel_str)
                    LOGGER.info("Saved task: %s", out_path)
                    self._bump_category_usage(
                        scene_path, variant.action_key, task_path=out_path
                    )

                    if DEBUG:
                        env = get_current_env()
                        save_camera_view(env, "world_view", DEBUG_DIR / f"{task.uid}_view")

                    entry["next_index"] += 1
                    entry["existing"] += 1
                    total_generated += 1
                    info["success"] = info.get("success", 0) + 1
                    self._save_scene_usage(scene_usage_path, scene_usage)

                    success = True
                if stop_generation or success:
                    break

            if stop_generation:
                LOGGER.info("Stopping early due to total task cap.")
                break

            if not success:
                if len(attempt_scenes) >= len(available_scenes):
                    LOGGER.warning(
                        "[leaf=%s variant=%s] Unable to generate with remaining scenes; produced %d/%d.",
                        leaf_key,
                        variant.id,
                        entry["existing"],
                        self.num_per_family,
                    )
                    entry["disabled"] = True
                else:
                    LOGGER.info(
                        "[leaf=%s variant=%s] Deferring after %d scene attempts; try other families.",
                        leaf_key,
                        variant.id,
                        len(attempt_scenes),
                    )
                    entry["cooldown"] = 1
