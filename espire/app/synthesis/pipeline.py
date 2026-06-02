"""Pipeline orchestration and cache helpers for scene synthesis."""

import hashlib
import json
import random
import re
import time
import yaml

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from espire.app.synthesis.config import SceneConfig
from espire.app.synthesis.stage.base import GenerationStage
from espire.utils.logger import get_logger
from espire.utils.path import get_generated_config_path, get_project_data_path

# ---------------------------------------------------------------------------
# Stable hashing utilities
# ---------------------------------------------------------------------------

def _canonical(obj: Any) -> Any:
    if obj is None or isinstance(obj, (int, float, str, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_canonical(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _canonical(obj[k]) for k in sorted(obj.keys())}
    return str(obj)

def stable_hash(*parts: Any) -> str:
    """Compute a stable SHA-256 hash for arbitrary serializable parts.

    Args:
        parts: Values to hash after canonical serialization.

    Returns:
        Hex-encoded SHA-256 digest.
    """
    data = json.dumps(_canonical(parts), separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()

# ---------------------------------------------------------------------------
# NodeKey
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeKey:
    """Hashable node identity for a stage choice in a scene."""

    # Identity
    hash: str
    scene_id: str  # namespace for caching
    # Trace/index only (not part of the hash)
    parent: str | None
    stage_key: str
    choice_key: str

    @staticmethod
    def _slim_stage_key(stage_key: str) -> str:
        # For logs/UI only
        return stage_key.split("|", 1)[0]

    @staticmethod
    def build_with_prefix(
        scene_id: str,
        parent: str | None,
        stage_key: str,
        choice_key: str,
        cfg: "SceneConfig",
        prefix_pairs: list[tuple[str, str]] | None = None,
    ) -> "NodeKey":
        """Build a node key from scene identity and config content."""
        sig = {"scene_id": str(scene_id), "sig": cfg.get_hash_dict()}
        h = stable_hash(sig)
        return NodeKey(
            hash=h,
            scene_id=str(scene_id),
            parent=parent,
            stage_key=stage_key,
            choice_key=str(choice_key),
        )

# ---------------------------------------------------------------------------
# CacheStore (single JSON file, human-readable) with in-memory mirror
# ---------------------------------------------------------------------------

class CacheStore:
    """
    Human-readable single-file cache with an in-memory mirror.

    Layout on disk (unchanged):
      root/
        store.json
          {
            "nodes": {
              "<hash>": { ...payload... }
            },
            "node_index": {
              "<hash>": { "scene_id": "...", "parent": "...", "stage_key": "...", "choice_key": "...", "created_at": 171234.0 }
            },
            "scenes": {
              "<scene_id>": { "created_at": 171234.0, "roots": [...], "leaves": [...] }
            },
            "path_index": {
              "<path_hash>": "<node_hash>"
            }
          }
    """

    def __init__(self, root: str | Path):
        """Initialize the on-disk cache store under the given root."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.store_path = self.root / "store.json"
        if not self.store_path.exists():
            self._store = {"nodes": {}, "node_index": {}, "scenes": {}, "path_index": {}}
            self._atomic_write(self.store_path, self._store)
        else:
            # Load once into memory; keep it as the source of truth during the process
            raw = self.store_path.read_text(encoding="utf-8")
            self._store = json.loads(raw) if raw.strip() else {}
            self._store.setdefault("nodes", {})
            self._store.setdefault("node_index", {})
            self._store.setdefault("scenes", {})
            self._store.setdefault("path_index", {})

    # --- basic node ops (all in-memory; write-through on mutation) ---

    def has(self, node_hash: str) -> bool:
        """Check whether the cache contains a node hash.

        Args:
            node_hash: Node hash to look up.

        Returns:
            True if the node hash exists in the cache.
        """
        return node_hash in self._store["nodes"]

    def load(self, node_hash: str) -> SceneConfig:
        """Load a cached scene config by node hash.

        Args:
            node_hash: Node hash to load.

        Returns:
            Cached scene config for the given node hash.
        """
        payload = self._store["nodes"].get(node_hash)
        if payload is None:
            raise KeyError(f"node not found: {node_hash}")
        return SceneConfig.from_dict(payload)

    def save(self, node: NodeKey, cfg: SceneConfig) -> None:
        """Persist a cache node and its scene config.

        Args:
            node: Cache node metadata.
            cfg: Scene config to store.

        Returns:
            None.
        """
        if node.hash in self._store["nodes"]:
            return
        self._store["nodes"][node.hash] = cfg.to_dict()
        self._store["node_index"][node.hash] = {
            "scene_id": node.scene_id,
            "parent": node.parent,
            "stage_key": node.stage_key,
            "choice_key": node.choice_key,
            "created_at": time.time(),
        }
        self._atomic_write(self.store_path, self._store)

    # --- scene index helpers ---

    def log_scene(self, scene_id: str, roots: list[str], leaves: list[str]) -> None:
        """Record cached roots and leaves for a scene.

        Args:
            scene_id: Scene identifier.
            roots: Root node hashes for the scene.
            leaves: Leaf node hashes for the scene.

        Returns:
            None.
        """
        self._store["scenes"][scene_id] = {
            "created_at": time.time(),
            "roots": list(roots),
            "leaves": list(leaves),
        }
        self._atomic_write(self.store_path, self._store)

    def list_scenes(self) -> list[dict]:
        """List cached scene metadata ordered by creation time.

        Returns:
            List of scene metadata dictionaries.
        """
        items = []
        for sid, meta in self._store["scenes"].items():
            items.append({"scene_id": sid, **meta})
        items.sort(key=lambda r: r.get("created_at", 0), reverse=True)
        return items

    def get_scene(self, scene_id: str) -> dict | None:
        """Get cached metadata for one scene.

        Args:
            scene_id: Scene identifier.

        Returns:
            Scene metadata dictionary, or None when the scene is missing.
        """
        meta = self._store["scenes"].get(scene_id)
        if not meta:
            return None
        return {"scene_id": scene_id, **meta}

    # --- utils ---

    @staticmethod
    def _atomic_write(path: Path, obj: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        txt = json.dumps(obj, indent=2, ensure_ascii=False)
        tmp.write_text(txt, encoding="utf-8")
        tmp.replace(path)

    def has_path(self, path_hash: str) -> bool:
        """Check whether the path index contains a path hash.

        Args:
            path_hash: Path hash to look up.

        Returns:
            True if the path hash exists in the path index.
        """
        return path_hash in self._store["path_index"]

    def get_by_path(self, path_hash: str) -> str | None:
        """Resolve a cached node hash from a path hash.

        Args:
            path_hash: Path hash to resolve.

        Returns:
            Cached node hash, or None when the path is unbound.
        """
        return self._store["path_index"].get(path_hash)

    def bind_path(self, path_hash: str, node_hash: str) -> None:
        """Bind a path hash to a cached node hash.

        Args:
            path_hash: Path hash to bind.
            node_hash: Node hash to store for the path.

        Returns:
            None.
        """
        self._store["path_index"][path_hash] = node_hash
        self._atomic_write(self.store_path, self._store)

# ---------------------------------------------------------------------------
# Stage0 wrapper
# ---------------------------------------------------------------------------

class Stage0Configs:
    """Wrapper around a config generator to provide deterministic choice ids."""

    STR_ID = "Stage0@1"

    def __init__(self, generator: Callable[[], list[SceneConfig]]):
        """Wrap a config generator with stable integer choices."""
        self._gen = generator
        self._cache: list[SceneConfig] | None = None

    def get_choices(self) -> Sequence[int]:
        """Return deterministic integer choices for generated configs.

        Returns:
            Sequence of stable integer choices.
        """
        if self._cache is None:
            self._cache = self._gen()
        return list(range(len(self._cache)))

    def execute(self, idx: int) -> SceneConfig:
        """Return the generated config at a choice index.

        Args:
            idx: Index of the generated config to return.

        Returns:
            Generated scene config at the requested index.
        """
        if self._cache is None:
            self._cache = self._gen()
        return self._cache[idx]

# ---------------------------------------------------------------------------
# PipelineRunner
# ---------------------------------------------------------------------------

def _dump_yaml_ordered(obj: dict, path: Path) -> None:
    """Dump YAML with preserved key order and block formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            obj,
            f,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )

class PipelineRunner:
    """Run multi-stage generation pipelines with caching and export support."""

    LOGGER = get_logger(__qualname__)

    def __init__(self, cache: CacheStore, stages: list[type[GenerationStage]]):
        """Initialize the runner with a cache store and ordered stages."""
        self.cache: CacheStore = cache
        self.stages: list[type[GenerationStage]] = stages

    # ---------------- Helpers (naming/export/meta) ----------------
    @staticmethod
    def _safe_name(s: str, max_len: int = 200) -> str:
        illegal = r'[<>:"/\\|?*\n\r\t]'
        s = re.sub(illegal, "_", str(s)).strip().rstrip(" .")
        s = re.sub(r"\s+", "_", s)
        return s[:max_len] if len(s) > max_len else s

    @staticmethod
    def _stage_slug(stage_info: dict[str, str], keys: list[str] | None = None) -> str:
        if not stage_info:
            return "stage"
        if keys is None:
            keys = sorted(stage_info.keys())
        pairs = [f"{k}={stage_info.get(k, '')}" for k in keys]
        return PipelineRunner._safe_name("+".join(pairs)) or "stage"

    @staticmethod
    def _build_filename_fields(
        cfg: "SceneConfig",
        leaf_hash: str,
        stage_keys: list[str] | None = None,
    ) -> dict[str, str]:
        slug = PipelineRunner._stage_slug(cfg.stage_info, keys=stage_keys)
        h8 = leaf_hash[:8]
        info_str = f"{slug}__{h8}"

        d = cfg.get_hash_dict()
        full_parts = [d.get("category_id", "")]
        si = d.get("stage_info", {}) or {}
        for k in sorted(si.keys()):
            full_parts.append(f"{k}={si[k]}")
        full_str = "__".join(full_parts)
        full_safe = PipelineRunner._safe_name(full_str)

        return {"info": info_str, "full": full_safe}

    @staticmethod
    def _with_meta(
        raw: dict,
        *,
        cfg: "SceneConfig",
        scene_id: str,
        leaf_hash: str,
        stage_path: list[tuple[str, str]] | None = None,
    ) -> dict:
        raw_meta = raw.get("meta", {})
        meta = raw_meta.copy() if isinstance(raw_meta, dict) else {}
        meta.update(
            {
                "scene_id": str(scene_id),
                "leaf_hash": leaf_hash,
                "hashdict": cfg.get_hash_dict(),
            }
        )
        out = raw.copy()
        out["meta"] = meta
        return out

    # ---------------- Hash helpers ----------------
    @staticmethod
    def _path_hash(scene_id: str, prefix: list[tuple[str, str]]) -> str:
        return stable_hash({"scene_id": scene_id, "path": prefix})

    @staticmethod
    def _content_hash(scene_id: str, cfg: "SceneConfig") -> str:
        return stable_hash({"scene_id": scene_id, "sig": cfg.get_hash_dict()})

    # ---------------- Cache orchestration ----------------
    def _get_or_execute(
        self,
        *,
        scene_id: str,
        stage_key: str,
        parent_hash: str | None,
        prefix_now: list[tuple[str, str]],
        execute_fn: Callable[[Any], "SceneConfig"],
        choice: Any,
    ) -> tuple["SceneConfig", str]:
        """Load a cached stage result or execute the stage once."""
        path_hash = self._path_hash(scene_id, prefix_now)

        node_hash = self.cache.get_by_path(path_hash)
        if node_hash and self.cache.has(node_hash):
            cfg = self.cache.load(node_hash)
            return cfg, node_hash

        # Cache miss (or stale path_index): execute once
        out_cfg = None
        while out_cfg is None:
            out_cfg = execute_fn(choice)

        content_hash = self._content_hash(scene_id, out_cfg)
        node = NodeKey(
            hash=content_hash,
            scene_id=scene_id,
            parent=parent_hash,
            stage_key=stage_key,
            choice_key=str(choice),
        )
        if not self.cache.has(node.hash):
            self.cache.save(node, out_cfg)
        self.cache.bind_path(path_hash, node.hash)

        return out_cfg, node.hash

    # ---------------- Export (batch) ----------------
    def export_results(
        self,
        leaves_by_scene: dict[str, list[str]],
        out_dir: str | Path,
        *,
        filename_scheme: str = "{info}.yaml",
        stage_keys: list[str] | None = None,
    ) -> list[Path]:
        """Export cached scene leaves to YAML files."""
        log = self.LOGGER
        out_root = Path(out_dir)
        written: list[Path] = []

        for scene_id, leaf_hashes in leaves_by_scene.items():
            for idx, h in enumerate(leaf_hashes):
                try:
                    cfg = self.cache.load(h)
                except KeyError:
                    log.warning(
                        "[Export] leaf %s not found in cache; skipped", h[:8]
                    )
                    continue

                category_id = cfg.get_category_id()
                rel_dir = Path(self._safe_name(category_id)) / self._safe_name(scene_id)

                fields = self._build_filename_fields(
                    cfg, leaf_hash=h, stage_keys=stage_keys
                )
                try:
                    raw_name = filename_scheme.format(
                        info=fields["info"], idx=idx, full=fields["full"]
                    )
                except KeyError:
                    raw_name = f"{fields['info']}.yaml"

                safe_name = self._safe_name(raw_name)
                if not safe_name.lower().endswith(".yaml"):
                    safe_name = f"{safe_name}.yaml"
                out_path = out_root / rel_dir / safe_name

                # Fast skip if already exported
                if out_path.exists() and out_path.stat().st_size > 0:
                    log.info("[Export] skip existing %s", out_path.name)
                    continue

                payload = self._with_meta(
                    raw=cfg.raw_config,
                    cfg=cfg,
                    scene_id=str(scene_id),
                    leaf_hash=h,
                    stage_path=None,
                )
                _dump_yaml_ordered(payload, out_path)
                log.info("[Export] wrote %s", out_path.as_posix())
                written.append(out_path)

        return written

    def export_if_generated(
        self,
        scene_id: str,
        out_dir: str | Path,
        *,
        filename_scheme: str = "{info}.yaml",
        stage_keys: list[str] | None = None,
    ) -> bool:
        """Export a scene only when cached leaves already exist."""
        meta = self.cache.get_scene(scene_id)
        if not meta:
            self.LOGGER.info(
                "[Export] scene %s not found in cache; skip", scene_id
            )
            return False

        leaves = meta.get("leaves", [])
        if not leaves:
            self.LOGGER.info(
                "[Export] scene %s has no leaves; skip", scene_id
            )
            return False

        self.export_results(
            {scene_id: leaves},
            out_dir,
            filename_scheme=filename_scheme,
            stage_keys=stage_keys,
        )
        return True

    # ---------------- Run (full scene) ----------------
    def run_scene(
        self,
        scene_id: str,
        dataerator: Callable[[], list[SceneConfig]],
        *,
        export_each_leaf: bool = False,
        out_dir: str | Path | None = None,
        filename_scheme: str = "{info}.yaml",
        stage_keys: list[str] | None = None,
    ) -> list[str]:
        """Run all stages for one scene and return the leaf hashes."""
        log = self.LOGGER
        log.info(
            "[Scene %s] start | cache=%s",
            scene_id,
            self.cache.store_path.as_posix(),
        )

        # ---- Scene-level fast path: if cache already has leaves, skip generation
        meta = self.cache.get_scene(scene_id)
        if meta:
            leaves_meta = meta.get("leaves", [])
            if leaves_meta and all(self.cache.has(h) for h in leaves_meta):
                log.info("[Scene %s] cache hit; skip generation", scene_id)
                if export_each_leaf:
                    if out_dir is None:
                        out_dir = get_project_data_path() / "generated_scenes"
                    self.export_results(
                        {scene_id: leaves_meta},
                        out_dir,
                        filename_scheme=filename_scheme,
                        stage_keys=stage_keys,
                    )
                return list(leaves_meta)

        # ---- Normal generation path
        stage0 = Stage0Configs(dataerator)
        stage0_key = f"{stage0.STR_ID}|{scene_id}"
        slim_stage0 = NodeKey._slim_stage_key(stage0_key)

        roots: list[tuple[list[tuple[str, str]], str, SceneConfig]] = []
        for idx in stage0.get_choices():
            prefix0 = [(slim_stage0, str(idx))]
            cfg0, node_hash0 = self._get_or_execute(
                scene_id=scene_id,
                stage_key=stage0_key,
                parent_hash=None,
                prefix_now=prefix0,
                execute_fn=stage0.execute,
                choice=idx,
            )
            roots.append((prefix0, node_hash0, cfg0))

        leaf_hashes: list[str] = []
        leaf_idx = 0
        if export_each_leaf and out_dir is None:
            out_dir = get_project_data_path() / "generated_scenes"
        out_root = Path(out_dir) if out_dir is not None else None

        frontier = roots
        if not self.stages:
            for prev_prefix, h, cfg in frontier:
                leaf_hashes.append(h)
                if export_each_leaf and out_root is not None:
                    category_id = cfg.get_category_id()
                    rel_dir = Path(self._safe_name(category_id)) / self._safe_name(
                        scene_id
                    )
                    fields = self._build_filename_fields(
                        cfg, leaf_hash=h, stage_keys=stage_keys
                    )
                    try:
                        raw_name = filename_scheme.format(
                            info=fields["info"], idx=leaf_idx, full=fields["full"]
                        )
                    except KeyError:
                        raw_name = f"{fields['info']}.yaml"
                    safe_name = self._safe_name(raw_name)
                    if not safe_name.lower().endswith(".yaml"):
                        safe_name = f"{safe_name}.yaml"
                    out_path = out_root / rel_dir / safe_name
                    if out_path.exists() and out_path.stat().st_size > 0:
                        log.info("[Export] skip existing %s", out_path.name)
                        leaf_idx += 1
                        continue
                    payload = self._with_meta(
                        raw=cfg.raw_config,
                        cfg=cfg,
                        scene_id=str(scene_id),
                        leaf_hash=h,
                        stage_path=prev_prefix,
                    )
                    _dump_yaml_ordered(payload, out_path)
                    log.info("[Export] wrote %s", out_path.as_posix())
                    leaf_idx += 1
        else:
            for si, stage_cls in enumerate(self.stages):
                stage_key = stage_cls.STR_ID
                slim_stage = NodeKey._slim_stage_key(stage_key)
                log.info("[Scene %s] enter %s", scene_id, stage_key)
                next_frontier: list[tuple[list[tuple[str, str]], str, SceneConfig]] = []
                is_last_stage = si == len(self.stages) - 1

                for prev_prefix, parent_hash, cfg_in in frontier:
                    stage = stage_cls(cfg_in)
                    for choice in list(stage.get_choices()):
                        prefix_now = prev_prefix + [(slim_stage, str(choice))]
                        cfg_out, node_hash = self._get_or_execute(
                            scene_id=scene_id,
                            stage_key=stage_key,
                            parent_hash=parent_hash,
                            prefix_now=prefix_now,
                            execute_fn=stage.execute,
                            choice=choice,
                        )

                        if is_last_stage:
                            leaf_hashes.append(node_hash)
                            if export_each_leaf and out_root is not None:
                                category_id = cfg_out.get_category_id()
                                rel_dir = Path(
                                    self._safe_name(category_id)
                                ) / self._safe_name(scene_id)
                                fields = self._build_filename_fields(
                                    cfg_out, leaf_hash=node_hash, stage_keys=stage_keys
                                )
                                try:
                                    raw_name = filename_scheme.format(
                                        info=fields["info"],
                                        idx=leaf_idx,
                                        full=fields["full"],
                                    )
                                except KeyError:
                                    raw_name = f"{fields['info']}.yaml"
                                safe_name = self._safe_name(raw_name)
                                if not safe_name.lower().endswith(".yaml"):
                                    safe_name = f"{safe_name}.yaml"
                                out_path = out_root / rel_dir / safe_name
                                if out_path.exists() and out_path.stat().st_size > 0:
                                    log.info(
                                        "[Export] skip existing %s", out_path.name
                                    )
                                    leaf_idx += 1
                                    continue
                                payload = self._with_meta(
                                    raw=cfg_out.raw_config,
                                    cfg=cfg_out,
                                    scene_id=str(scene_id),
                                    leaf_hash=node_hash,
                                    stage_path=prefix_now,
                                )
                                _dump_yaml_ordered(payload, out_path)
                                log.info("[Export] wrote %s", out_path.as_posix())
                                leaf_idx += 1
                        else:
                            next_frontier.append((prefix_now, node_hash, cfg_out))

                if not is_last_stage:
                    frontier = next_frontier

        root_hashes = [h for _, h, _ in roots]
        log.info(
            "[Scene %s] done. roots=%d, leaves=%d",
            scene_id,
            len(root_hashes),
            len(leaf_hashes),
        )
        self.cache.log_scene(scene_id, root_hashes, leaf_hashes)
        return leaf_hashes

    # ---------------- Run (interactive) ----------------
    def run_interactive(
        self,
        scene_id: str,
        dataerator: Callable[[], list[SceneConfig]],
        pause_fn: Callable[[str], None],
    ) -> str:
        """Run one random stage path and pause between stages."""
        log = self.LOGGER
        r = random.Random()

        # Scene-level fast path for interactive as well (optional)
        meta = self.cache.get_scene(scene_id)
        if meta:
            leaves_meta = meta.get("leaves", [])
            if leaves_meta and all(self.cache.has(h) for h in leaves_meta):
                # Pick a random existing leaf and return it
                leaf = r.choice(leaves_meta)
                log.info(
                    "[Scene %s] interactive cache hit; leaf=%s", scene_id, leaf[:8]
                )
                return leaf

        stage0 = Stage0Configs(dataerator)
        stage0_key = f"{stage0.STR_ID}|{scene_id}"
        slim_stage0 = NodeKey._slim_stage_key(stage0_key)

        choices0: Sequence[int] = stage0.get_choices()
        if not choices0:
            raise RuntimeError("Stage0 produced no configs")

        idx = r.choice(list(choices0))
        prefix = [(slim_stage0, str(idx))]
        cfg, node_hash = self._get_or_execute(
            scene_id=scene_id,
            stage_key=stage0_key,
            parent_hash=None,
            prefix_now=prefix,
            execute_fn=stage0.execute,
            choice=idx,
        )
        pause_fn(
            f"[Scene {scene_id}] Stage0 done (node={node_hash[:8]}). Press ENTER to continue..."
        )

        parent_hash = node_hash
        current_cfg = cfg

        for stage_cls in self.stages:
            stage_key = stage_cls.STR_ID
            slim_stage = NodeKey._slim_stage_key(stage_key)
            stage = stage_cls(current_cfg)

            choices = list(stage.get_choices())
            if not choices:
                raise RuntimeError(f"Stage {stage_key} returned no choices")

            choice = r.choice(choices)
            prefix = prefix + [(slim_stage, str(choice))]

            out_cfg, node_hash = self._get_or_execute(
                scene_id=scene_id,
                stage_key=stage_key,
                parent_hash=parent_hash,
                prefix_now=prefix,
                execute_fn=stage.execute,
                choice=choice,
            )
            pause_fn(
                f"[Scene {scene_id}] stage {stage_key} done (node={node_hash[:8]}). Press ENTER to continue..."
            )

            parent_hash = node_hash
            current_cfg = out_cfg

        self.cache.log_scene(scene_id, roots=[node_hash], leaves=[parent_hash])
        log.info(
            "[Scene %s] finished single random path. leaf=%s",
            scene_id,
            parent_hash[:8],
        )
        return parent_hash

    def run_batch(
        self,
        num: int,
        dataerator: Callable[[], list[SceneConfig]],
        export: bool = True,
    ) -> dict[str, list[str]]:
        """Run multiple scenes and optionally export each generated leaf."""
        results: dict[str, list[str]] = {}
        for i in range(num):
            scene_id = str(i)
            leaf_hashes = self.run_scene(
                scene_id=scene_id,
                dataerator=dataerator,
                export_each_leaf=export,
                out_dir=(get_project_data_path() / "generated_scenes")
                if export
                else None,
                filename_scheme="{info}.yaml",
                stage_keys=None,
            )
            results[scene_id] = leaf_hashes

        return results
