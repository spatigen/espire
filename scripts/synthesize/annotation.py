#!/usr/bin/env python3
"""
Generate graspability annotations for scene YAMLs under a root directory.

Outputs JSONL so completed scenes can be skipped on subsequent runs.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from espire.app.task.graspability import evaluate_scene_graspability
from espire.simulation import simulation_app
from espire.utils.path import get_generated_config_path


ROOT = Path(__file__).resolve().parents[2]


def collect_yaml_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.yaml") if p.is_file())


def rel_scene_path(scene: Path, root: Path) -> str:
    try:
        return scene.relative_to(root).as_posix()
    except Exception:
        return scene.as_posix()


def parse_args() -> argparse.Namespace:
    default_root = get_generated_config_path() / "scenes"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-root",
        type=str,
        default=str(default_root),
        help="Root directory that contains scene YAML files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSONL path (default: <scene-root>/graspable_annotations.jsonl).",
    )
    parser.add_argument(
        "--start-index",
        "--start-idx",
        type=int,
        default=0,
        help="Start index in sorted scene list (0-based, inclusive).",
    )
    parser.add_argument(
        "--end-index",
        "--end-idx",
        type=int,
        default=None,
        help="End index in sorted scene list (0-based, exclusive).",
    )
    parser.add_argument(
        "--skip-recorded",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Skip scenes already recorded in output JSONL (default: on). "
            "Use --no-skip-recorded to rerun recorded scenes."
        ),
    )
    return parser.parse_args()


def load_done_scenes(path: Path, scene_root: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            scene = obj.get("scene")
            if not isinstance(scene, str) or not scene:
                continue
            done.add(scene)
            try:
                rel = Path(scene).relative_to(scene_root).as_posix()
                done.add(rel)
            except Exception:
                pass
    return done


def main() -> int:
    args = parse_args()
    scene_root = Path(args.scene_root)
    if not scene_root.is_absolute():
        scene_root = (ROOT / scene_root).resolve()

    if not scene_root.exists():
        raise FileNotFoundError(f"Scene root not found: {scene_root}")

    output_path = (
        Path(args.output)
        if args.output
        else scene_root / "graspable_annotations.jsonl"
    )
    if not output_path.is_absolute():
        output_path = (ROOT / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    scene_files_all = collect_yaml_files(scene_root)
    total_scene_count = len(scene_files_all)

    start_index = args.start_index
    end_index = total_scene_count if args.end_index is None else args.end_index
    if start_index < 0:
        raise ValueError(f"--start-index must be >= 0, got {start_index}")
    if end_index < 0:
        raise ValueError(f"--end-index must be >= 0, got {end_index}")
    if start_index > end_index:
        raise ValueError(
            f"--start-index ({start_index}) must be <= --end-index ({end_index})"
        )
    if start_index > total_scene_count:
        raise ValueError(
            f"--start-index ({start_index}) exceeds scene count ({total_scene_count})"
        )
    end_index = min(end_index, total_scene_count)
    scene_files = scene_files_all[start_index:end_index]

    done = load_done_scenes(output_path, scene_root) if args.skip_recorded else set()
    run_id = datetime.now(timezone.utc).isoformat()

    print(f"Found {total_scene_count} scene YAML files under: {scene_root}")
    print(
        f"Processing slice [{start_index}:{end_index}] "
        f"({len(scene_files)} scene(s))"
    )
    if args.skip_recorded:
        print(f"Loaded {len(done)} recorded scene key(s) from: {output_path}")
    else:
        print("Skipping recorded-scene filter: rerun mode enabled.")

    with output_path.open("a", encoding="utf-8") as f:
        for local_idx, scene_path in enumerate(scene_files, start=1):
            global_idx = start_index + local_idx
            rel = rel_scene_path(scene_path, scene_root)
            if rel in done:
                print(
                    f"[{global_idx}/{total_scene_count}] "
                    f"(slice {local_idx}/{len(scene_files)}) {rel}: skipped"
                )
                continue

            try:
                result = evaluate_scene_graspability(scene_path)
                row = {
                    "scene": rel,
                    "ok": True,
                    "table_books": result["table_books"],
                    "graspable_books": result["graspable_books"],
                    "book_poses": result["book_poses"],
                    "run_id": run_id,
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    f"[{global_idx}/{total_scene_count}] "
                    f"(slice {local_idx}/{len(scene_files)}) {rel}: "
                    f"{len(result['graspable_books'])}/{len(result['table_books'])} graspable"
                )
            except Exception as exc:
                row = {"scene": rel, "ok": False, "error": str(exc), "run_id": run_id}
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    f"[{global_idx}/{total_scene_count}] "
                    f"(slice {local_idx}/{len(scene_files)}) {rel} failed: {exc}"
                )

    print(f"Wrote graspability annotations to {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
