"""Helpers for evaluating graspability on generated scenes."""

from pathlib import Path
from typing import Any, Iterable

import hydra
from omegaconf import OmegaConf

from espire.app.task.env import InteractEnv
from espire.app.task.semantic.resolver import books_on_table
from espire.app.task.solver.grasp import GraspSolver
from espire.simulation.env.object.book import BookFace
from espire.utils.path import get_generated_config_path, prepare_scene_tmp


def build_env_from_scene(
    scene_path: Path, *, planner_port: str | int | None = None
) -> InteractEnv:
    """Load a scene YAML into an ``InteractEnv`` instance.

    Args:
        scene_path: Path to the generated scene YAML file.
        planner_port: Optional planner port override.

    Returns:
        Initialized interaction environment for the scene.
    """
    prepare_scene_tmp(scene_path.as_posix())
    with hydra.initialize_config_dir(
        config_dir=get_generated_config_path().absolute().as_posix(),
        version_base=None,
    ):
        cfg = hydra.compose(config_name="tmp")
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    if planner_port is None:
        return InteractEnv(cfg_dict)
    return InteractEnv(cfg_dict, planner_port=str(planner_port))


def list_grasp_pose_candidates() -> list[dict[str, str]]:
    """List grasp-pose candidates in a label-friendly format.

    Returns:
        Candidate constraint, facing, and up-face labels.
    """
    poses: list[dict[str, str]] = []
    for constraint, pairs in GraspSolver.CANDIDATES_GRASP_CHOICE.items():
        for facing, up_align in pairs:
            poses.append(
                {
                    "constraint": constraint,
                    "facing": facing.value,
                    "up": up_align.value,
                }
            )
    return poses


def _candidate_pose_pairs() -> list[tuple[str, BookFace, BookFace]]:
    pairs: list[tuple[str, BookFace, BookFace]] = []
    for constraint, entries in GraspSolver.CANDIDATES_GRASP_CHOICE.items():
        for facing, up_align in entries:
            pairs.append((constraint, facing, up_align))
    return pairs


def find_graspable_table_books(
    env: InteractEnv,
    *,
    books: Iterable | None = None,
    hard_fallback: bool = True,
    force: bool = True,
) -> dict[str, list[dict[str, str]]]:
    """Find table books that admit at least one solvable grasp pose.

    Args:
        env: Interaction environment to evaluate.
        books: Optional iterable of books to evaluate instead of auto-querying.
        hard_fallback: Whether to allow hard fallback planning in the solver.
        force: Whether to force fresh solve attempts.

    Returns:
        Mapping from book name to solvable grasp-pose descriptors.
    """
    table_books = list(books) if books is not None else books_on_table(env=env)
    candidates = _candidate_pose_pairs()
    solver = GraspSolver(env)

    result: dict[str, list[dict[str, str]]] = {}
    for book in table_books:
        solved: list[dict[str, str]] = []
        for constraint, facing, up_align in candidates:
            ok, _ = solver.solve_pose(
                book,
                facing,
                up_align,
                hard_fallback=hard_fallback,
                force=force,
            )
            if ok:
                solved.append(
                    {
                        "constraint": constraint,
                        "facing": facing.value,
                        "up": up_align.value,
                    }
                )
        if solved:
            result[book.name] = solved
    return result


def evaluate_scene_graspability(
    scene_path: Path,
    *,
    planner_port: str | int | None = None,
    hard_fallback: bool = True,
    force: bool = True,
) -> dict[str, Any]:
    """Evaluate solvable grasp poses for table books in a scene.

    Args:
        scene_path: Path to the generated scene YAML file.
        planner_port: Optional planner port override.
        hard_fallback: Whether to allow hard fallback planning in the solver.
        force: Whether to force fresh solve attempts.

    Returns:
        Scene-level graspability summary including solvable books and poses.
    """
    env = build_env_from_scene(scene_path, planner_port=planner_port)
    try:
        table_books = books_on_table(env=env)
        table_names = [b.name for b in table_books]
        pose_hits = find_graspable_table_books(
            env,
            books=table_books,
            hard_fallback=hard_fallback,
            force=force,
        )
        graspable_books = [name for name in table_names if name in pose_hits]
        return {
            "scene": scene_path.as_posix(),
            "table_books": table_names,
            "graspable_books": graspable_books,
            "book_poses": pose_hits,
        }
    finally:
        env.destroy()
