"""
Batch export raw task scenes as USD plus preview image(s) and metadata.

For each task YAML under the selected task root:
- load the referenced scene
- initialize the task environment with scene init info
- export the current stage to `scene.usd`
- capture preview image(s)
- write `task_info.yaml`
"""

from __future__ import annotations

from typing import Iterable
import argparse
import hashlib
import os
import re
import sys
import traceback
from pathlib import Path

import cv2
import hydra
import yaml
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from espire.utils.path import (
    get_generated_config_path,
    get_runtime_path,
    get_root_path,
    prepare_scene_tmp,
)

ROOT_PATH = get_root_path()
CONFIG_PATH = get_generated_config_path()
SIMULATION_APP = None
ASSET_EXPORT_PREFIX = "espire/data/assets/"
ASSET_EXPORT_ABS_PREFIX = (
    (ROOT_PATH / "espire" / "data" / "assets").as_posix().rstrip("/") + "/"
)


def _collect_task_files(task_root: Path) -> list[Path]:
    if task_root.is_file():
        return [task_root]
    return sorted(
        path
        for path in task_root.rglob("*.yaml")
        if path.is_file()
    )


def _build_env(
    scene_path: Path,
    scene_init_info: dict | None,
) -> tuple[InteractEnv, Path]:
    from espire.app.task.env import InteractEnv

    tmp_name = "tmp_task_export.yaml"
    cfg_name = prepare_scene_tmp(scene_path.as_posix(), tmp_name=tmp_name)
    tmp_path = Path(CONFIG_PATH) / tmp_name

    GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(
        config_dir=CONFIG_PATH.absolute().as_posix(),
        version_base=None,
    ):
        cfg = hydra.compose(config_name=cfg_name)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(cfg_dict, dict)

    if scene_init_info:
        cfg_dict = cfg_dict | scene_init_info

    env = InteractEnv(cfg_dict)
    return env, tmp_path


def _summarize_objects(objs: Iterable) -> list[str]:
    if not isinstance(objs, (list, tuple)):
        objs = [objs]
    summary = []
    for obj in objs:
        name = getattr(obj, "name", None)
        if name is None and hasattr(obj, "get_name"):
            name = obj.get_name()
        summary.append(name or str(obj))
    return summary


def _serialize_goal_results(results: list) -> list:
    serialized = []
    for result in results:
        if isinstance(result, (bool, int, float, str)) or result is None:
            serialized.append(result)
        else:
            serialized.append(str(result))
    return serialized


def _task_camera_name(env: InteractEnv, camera: str) -> str:
    if camera == "world":
        return env.get_world_view_name()
    if camera == "ego":
        return env.get_ego_view_name()
    raise ValueError(f"Unsupported task preview camera: {camera}")


def _save_camera_view(env: InteractEnv, camera: str, out_path: Path) -> None:
    cam_name = _task_camera_name(env, camera)
    obs = env.camera_manager.get_observations([cam_name])
    rgba = obs[cam_name]["rgba"]
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    cv2.imwrite(out_path.as_posix(), bgr)


def _preview_cameras(camera_arg: str) -> list[str]:
    if camera_arg == "all":
        return ["world", "ego"]
    return [camera_arg]


def _relpath(path: Path) -> str:
    try:
        return path.relative_to(ROOT_PATH).as_posix()
    except Exception:
        return path.as_posix()


def _safe_name(name: str, fallback: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    safe = safe.strip("_")
    return safe or fallback


def _safe_output_dirname(
    raw_name: str,
    fallback: str = "task",
    max_raw_len: int = 120,
    max_base_len: int = 96,
) -> str:
    trimmed = raw_name.strip()
    has_invalid = bool(re.search(r'[<>:"/\\|?*\x00-\x1F]', trimmed))
    has_invalid = has_invalid or trimmed.endswith(".") or trimmed.endswith(" ")
    if trimmed and (not has_invalid) and len(trimmed) <= max_raw_len:
        return trimmed

    safe = _safe_name(trimmed or raw_name, fallback)
    digest = hashlib.sha1(raw_name.encode("utf-8")).hexdigest()[:10]
    if len(safe) > max_base_len:
        safe = safe[:max_base_len].rstrip("_-")
    return f"{safe}__{digest}"


def _normalize_exported_stage_paths(usd_path: Path) -> None:
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(usd_path.as_posix())
    if layer is None:
        raise RuntimeError(f"Failed to reopen exported stage: {usd_path}")

    rel_prefix = os.path.relpath(ROOT_PATH / "espire" / "data" / "assets", usd_path.parent)
    rel_prefix = Path(rel_prefix).as_posix().rstrip("/") + "/"
    text = layer.ExportToString()
    placeholder = "__ESPIRE_ASSET_PREFIX__"
    normalized = text.replace(f"@{ASSET_EXPORT_ABS_PREFIX}", f"@{placeholder}")
    normalized = normalized.replace(f"@./{ASSET_EXPORT_PREFIX}", f"@{placeholder}")
    normalized = normalized.replace(f"@{ASSET_EXPORT_PREFIX}", f"@{placeholder}")
    normalized = normalized.replace(placeholder, rel_prefix)
    if normalized == text:
        return

    layer.ImportFromString(normalized)
    layer.Save()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch export raw task scenes as USD, image, and metadata."
    )
    parser.add_argument(
        "--task-root",
        type=Path,
        default=Path("data") / "tasks",
        help="Directory (or file) containing task YAMLs.",
    )
    parser.add_argument(
        "--scene-root",
        type=Path,
        default=Path("data") / "scenes",
        help="Directory containing scene YAMLs referenced by tasks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_runtime_path() / "task_exports",
        help="Directory to write exported task bundles.",
    )
    parser.add_argument(
        "--camera",
        choices=("world", "ego", "all"),
        default="world",
        help=(
            "Preview camera(s) to capture. "
            "world writes world_view.png; ego writes ego_view.png; all writes both."
        ),
    )
    return parser.parse_args()


def main() -> None:
    global SIMULATION_APP

    args = parse_args()

    task_root = args.task_root if args.task_root.is_absolute() else ROOT_PATH / args.task_root
    scene_root = args.scene_root if args.scene_root.is_absolute() else ROOT_PATH / args.scene_root
    output_root = args.output_dir if args.output_dir.is_absolute() else ROOT_PATH / args.output_dir

    if not task_root.exists():
        print(f"Task root does not exist, nothing to export: {task_root}")
        return
    if not scene_root.exists():
        print(f"Scene root does not exist, nothing to export: {scene_root}")
        return

    task_files = _collect_task_files(task_root)
    if not task_files:
        print(f"No task YAMLs found under {task_root}")
        return

    original_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]]
        from espire.simulation import simulation_app
    finally:
        sys.argv = original_argv
    from espire.app.task.semantic.parsing import TaskInstance

    SIMULATION_APP = simulation_app
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(task_files)} task YAML(s).")

    exported = 0
    for idx, task_path in enumerate(task_files, 1):
        print(f"\n=== [{idx}/{len(task_files)}] {task_path} ===")
        env = None
        tmp_path = None

        try:
            task, scene_rel_path = TaskInstance.from_yaml(task_path)
            scene_path = scene_root / scene_rel_path
            if not scene_path.exists():
                print(f"[SKIP] Scene not found for task: {task_path}")
                continue

            env, tmp_path = _build_env(
                scene_path=scene_path,
                scene_init_info=task.scene_init_info,
            )
            task.initialize(env)

            candidates = _summarize_objects(task.grounding_values)
            goal_results = [pred() for pred in task.goal_preds]

            ident = task.uid or task_path.stem
            out_dir = output_root / _safe_output_dirname(ident, fallback=task_path.stem)
            out_dir.mkdir(parents=True, exist_ok=True)

            info_path = out_dir / "task_info.yaml"
            usd_path = out_dir / "scene.usd"

            info = {
                "task_yaml": _relpath(task_path),
                "scene_yaml": _relpath(scene_path),
                "uid": task.uid,
                "sentence": task.sentence,
                "var_exprs": task.var_exprs,
                "grounding_candidates": candidates,
                "goal_expressions": task.goal_exprs,
                "action_key": task.action_key,
            }
            with open(info_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(info, f, sort_keys=False, allow_unicode=True)

            env.world.stage.GetRootLayer().Export(usd_path.as_posix())
            _normalize_exported_stage_paths(usd_path)
            for camera in _preview_cameras(args.camera):
                _save_camera_view(env, camera, out_dir / f"{camera}_view.png")

            exported += 1
            print(f"[OK] exported {ident} -> {out_dir}")

        except Exception as exc:
            print(f"[ERROR] Failed on {task_path}: {exc}")
            traceback.print_exc()

        finally:
            if env is not None:
                env.clear()
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()

    print(f"\nDone. exported={exported}, output={output_root}")


if __name__ == "__main__":
    try:
        main()
    finally:
        if SIMULATION_APP is not None:
            SIMULATION_APP.close()
