"""Utilities to rerun a subset of synthesis stages on an already-generated YAML."""

from __future__ import annotations

from copy import deepcopy
import random
import time
from pathlib import Path
from typing import Mapping, Type, Iterable

import yaml

from espire.app.synthesis.config import SceneConfig
from espire.app.synthesis.pipeline import PipelineRunner, stable_hash
from espire.app.synthesis.stage.base import GenerationStage
from espire.app.synthesis.stage.floor import FloorDecoPlacementStage
from espire.app.synthesis.stage.shelf import ShelfPlacementStage
from espire.app.synthesis.stage.table import TablePlacementStage
from espire.simulation.utils.asset import AssetLoader


_STAGE_ORDER: list[Type[GenerationStage]] = [
    TablePlacementStage,
    ShelfPlacementStage,
    FloorDecoPlacementStage,
]


def _parse_category_id(category_id: str | None) -> tuple[str, str]:
    pick = "less"
    place = "mixed"
    if category_id:
        parts = dict(
            kv.split(":", 1) for kv in category_id.split("|") if ":" in kv
        )
        pick = parts.get("PICK", pick)
        place = parts.get("PLACE", place)
    return pick, place


def _parse_shelf_id(raw_defaults: list | None) -> str:
    shelf_id = ""
    if not raw_defaults:
        return shelf_id
    for item in raw_defaults:
        if not isinstance(item, dict):
            continue
        for k, v in item.items():
            if isinstance(k, str) and k.startswith("shelf/"):
                shelf_id = str(v)
                break
    return shelf_id


def _strip_stage_outputs(raw_cfg: dict, stage_cls: Type[GenerationStage]) -> dict:
    cfg = deepcopy(raw_cfg)
    books = cfg.get("books", {}) or {}
    decos = cfg.get("decorations", {}) or {}

    if stage_cls is TablePlacementStage:
        # Remove table books and table decorations
        cfg["books"] = {
            k: v for k, v in books.items() if v.get("reference") != "table"
        }
        cfg["decorations"] = {
            k: v for k, v in decos.items() if not k.startswith("on_table_deco")
        }
    elif stage_cls is ShelfPlacementStage:
        cfg["books"] = {
            k: v for k, v in books.items() if v.get("reference") != "shelf"
        }
        cfg["decorations"] = {
            k: v for k, v in decos.items() if not k.startswith("on_shelf_deco")
        }
    elif stage_cls is FloorDecoPlacementStage:
        cfg["decorations"] = {
            k: v
            for k, v in decos.items()
            if k not in ("table_back_deco", "shelf_aside_deco")
        }
    return cfg


def _stage_choice_for(
    stage: GenerationStage,
    stage_choices: Mapping[str, str] | None,
    original_stage_info: Mapping[str, str] | None,
) -> str | None:
    choices = stage.get_choices()
    if not choices:
        return None

    override = None
    if stage_choices:
        if stage.__class__.__name__ in stage_choices:
            override = stage_choices[stage.__class__.__name__]
        elif stage.STR_ID in stage_choices:
            override = stage_choices[stage.STR_ID]
    if isinstance(override, str) and override.lower() == "random":
        return random.choice(list(choices))
    if override is not None:
        if override not in choices:
            raise ValueError(
                f"Invalid choice '{override}' for {stage.__class__.__name__}; "
                f"valid: {sorted(choices)}"
            )
        return override

    original = None
    if original_stage_info:
        if stage.__class__.__name__ in original_stage_info:
            original = original_stage_info[stage.__class__.__name__]
        elif stage.STR_ID in original_stage_info:
            original = original_stage_info[stage.STR_ID]
    if original in choices:
        return original

    return random.choice(list(choices))


def _load_config_from_yaml(
    yaml_path: Path,
) -> tuple[SceneConfig, dict]:
    raw = yaml.safe_load(yaml_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML content at {yaml_path}")

    meta = raw.pop("meta", {}) or {}
    hashdict = meta.get("hashdict", {}) or {}

    stage_info = hashdict.get("stage_info") or meta.get("stage_info") or {}
    category_id = hashdict.get("category_id") or meta.get("category_id")
    pick_category, place_category = _parse_category_id(category_id)

    defaults = raw.get("defaults", []) or []
    shelf_id = _parse_shelf_id(defaults)

    books = raw.get("books", {}) or {}
    num_books = max(len(books), 1)

    cfg = SceneConfig(
        pick_category=pick_category,
        num_books=num_books,
        place_category=place_category,
        shelf_id=shelf_id,
        raw_config=raw,
        available_book_list=AssetLoader.get_book_list(),
        placed_books=len(books),
        stage_info=stage_info,
    )
    return cfg, meta


def rerun_stages_from_yaml(
    yaml_path: str | Path,
    stages_to_rerun: Iterable[Type[GenerationStage]],
    *,
    stage_choices: Mapping[str, str] | None = None,
    pick_override: str | None = None,
    out_path: str | Path | None = None,
    scene_id: str | None = None,
    max_stage_attempts: int = 100,
    retry_delay: float = 0.0,
) -> Path:
    """
    Reload an exported scene YAML, rerun selected stages, and write a new YAML.

    Args:
        yaml_path: Path to an existing generated scene YAML.
        stages_to_rerun: Iterable of stage classes to rerun (e.g., [TablePlacementStage]).
        stage_choices: Mapping of stage name/STR_ID -> choice key to use (Mapping[...] | None).
                       Use value "random" to force a random choice for a stage.
                       If omitted, prefer the original stage choice when available;
                       otherwise sample uniformly from the stage's choices.
        pick_override: PICK category override (str | None; keeps PLACE unchanged).
        out_path: Output path (str | Path | None). Defaults to '<orig>.rerun.yaml'.
        scene_id: Scene id for meta (str | None); defaults to the original meta scene_id
                  or "rerun".
        max_stage_attempts: Max attempts per stage. Use -1 to retry until success.
        retry_delay: Seconds to wait between failed attempts.
    """
    yaml_path = Path(yaml_path)
    rerun_set = {cls for cls in stages_to_rerun}

    cfg, meta = _load_config_from_yaml(yaml_path)
    if pick_override:
        cfg = cfg.copy(pick_category=str(pick_override))
    scene_id = scene_id or meta.get("scene_id") or "rerun"

    stage_info = dict(cfg.stage_info)
    original_stage_info = dict(stage_info)
    raw_cfg = cfg.raw_config

    for stage_cls in _STAGE_ORDER:
        if stage_cls not in rerun_set:
            continue

        raw_cfg = _strip_stage_outputs(raw_cfg, stage_cls)
        stage_info.pop(stage_cls.__name__, None)

        cfg = cfg.copy(
            raw_config=raw_cfg,
            placed_books=len(raw_cfg.get("books", {}) or {}),
            stage_info=dict(stage_info),
        )

        stage = stage_cls(cfg)
        choice = _stage_choice_for(stage, stage_choices, original_stage_info)
        if choice is None:
            # nothing to do for this stage
            continue

        attempt = 0
        last_exc: Exception | None = None
        cfg_next = None
        while max_stage_attempts == -1 or attempt < max_stage_attempts:
            attempt += 1
            try:
                stage = stage_cls(cfg)
                cfg_next = stage.execute(choice)
                if cfg_next is not None:
                    break
                last_exc = RuntimeError(
                    f"{stage_cls.__name__} returned None with choice '{choice}'"
                )
            except Exception as exc:
                last_exc = exc
            if (max_stage_attempts == -1 or attempt < max_stage_attempts) and retry_delay > 0:
                time.sleep(retry_delay)
        else:
            raise RuntimeError(
                f"{stage_cls.__name__} failed with choice '{choice}' "
                f"after {attempt} attempt(s)"
            ) from last_exc

        if cfg_next is None:
            raise RuntimeError(
                f"{stage_cls.__name__} failed with choice '{choice}'"
            ) from last_exc

        cfg = cfg_next
        raw_cfg = cfg.raw_config
        stage_info = cfg.stage_info

    leaf_hash = stable_hash({"scene_id": scene_id, "sig": cfg.get_hash_dict()})
    payload = PipelineRunner._with_meta(
        raw_cfg,
        cfg=cfg,
        scene_id=scene_id,
        leaf_hash=leaf_hash,
        stage_path=None,
    )
    meta_out = payload.get("meta")
    if isinstance(meta_out, dict):
        meta_out["category_id"] = cfg.get_category_id()
        payload["meta"] = meta_out

    out_path = Path(out_path) if out_path else yaml_path.with_suffix(".rerun.yaml")
    out_path = out_path.with_name(PipelineRunner._safe_name(out_path.name))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)

    return out_path
