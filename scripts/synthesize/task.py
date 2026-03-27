"""
Task generation entry point for the new template pipeline.

Families are sampled with inverse-count weights to stay random while favoring
under-represented families, and hard caps stop sampling once limits are hit.
"""

import argparse
from argparse import BooleanOptionalAction
from pathlib import Path

from espire.app.task.sampler import TaskSampler
from espire.simulation import simulation_app

DEFAULT_SCENE_ROOT = Path("data/scenes")
DEFAULT_TASK_ROOT = Path("data/tasks")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate tasks for VLM evaluation (new templates)."
    )
    parser.add_argument(
        "--scene-root",
        type=Path,
        default=DEFAULT_SCENE_ROOT,
        help="Root directory containing scene YAMLs.",
    )
    parser.add_argument(
        "--task-root",
        type=Path,
        default=DEFAULT_TASK_ROOT,
        help="Output directory for generated task YAMLs.",
    )
    parser.add_argument(
        "--target-class",
        type=str,
        default="pick",
        choices=["pick", "place"],
        help="Top-level class of templates to generate.",
    )
    parser.add_argument(
        "--num-per-family",
        type=int,
        default=1,
        help="Target number of tasks per template family.",
    )
    parser.add_argument(
        "--max-trials-per-scene",
        type=int,
        default=1,
        help="How many times to try generating on a single scene before moving on.",
    )
    parser.add_argument(
        "--per-scene-task-limit",
        type=int,
        default=1,
        help="Maximum tasks per family allowed on a single scene.",
    )
    parser.add_argument(
        "--retry-failed-scenes",
        action=BooleanOptionalAction,
        default=False,
        help="Whether to retry scenes that have failed previously.",
    )
    parser.add_argument(
        "--total-task-limit",
        type=int,
        default=None,
        help="Global cap for total generated tasks (across families).",
    )
    parser.add_argument(
        "--start-index",
        "--start-idx",
        type=int,
        default=None,
        help="Minimum numeric filename index to start from in each variant directory.",
    )
    parser.add_argument(
        "--place-grasp-setup",
        type=str,
        choices=["set", "pre_grasp"],
        default="set",
        help="How to obtain a grasped book before place tasks.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    collector = TaskSampler(
        scene_root=args.scene_root,
        task_root=args.task_root,
        num_per_family=args.num_per_family,
        max_trials_per_scene=args.max_trials_per_scene,
        per_scene_task_limit=args.per_scene_task_limit,
        retry_failed_scenes=args.retry_failed_scenes,
        total_task_limit=args.total_task_limit,
        place_grasp_setup=args.place_grasp_setup,
        start_index=args.start_index,
    )
    collector.run(target_class=args.target_class)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
