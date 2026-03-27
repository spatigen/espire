import argparse
import random
import time
import traceback
import yaml
from pathlib import Path
from espire.app.synthesis.config import SceneConfig, SceneConfigGenerator
from espire.app.synthesis.stage.on_table import TablePlacementStage
from espire.app.synthesis.stage.on_shelf import ShelfPlacementStage
from espire.app.synthesis.stage.on_floor import FloorDecoPlacementStage
from espire.app.synthesis.stage.stage import GenerationStage
from espire.utils.logger import get_logger

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
LOGGER = get_logger(__name__)
DEFAULT_STAGE_ATTEMPTS = 100
DEFAULT_RETRY_DELAY = 0.0
_PICK_KEY = "__pick__"


def dump_yaml_ordered(obj: dict, path: Path) -> None:
    """Dump YAML preserving order and unicode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            obj,
            f,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )


def _weight_from_proportion(p: float, min_weight: float = 0.1, power: float = 1.0) -> float:
    """Higher weight for smaller proportions; bounded to avoid zero probability."""
    w = (1.0 - p) ** power
    return max(min_weight, w)


def _choice_weights_from_proportions(
    choices: list[str],
    counts: dict[str, int],
    min_weight: float = 0.1,
    power: float = 1.0,
) -> list[float]:
    total = sum(counts.get(c, 0) for c in choices)
    if total <= 0:
        return [1.0 for _ in choices]
    weights: list[float] = []
    for c in choices:
        p = counts.get(c, 0) / total
        weights.append(_weight_from_proportion(p, min_weight=min_weight, power=power))
    return weights


def _weighted_choice(choices: list[str], counts: dict[str, int]) -> str:
    weights = _choice_weights_from_proportions(choices, counts)
    return random.choices(choices, weights=weights, k=1)[0]


# ---------------------------------------------------------
# Random generation
# ---------------------------------------------------------
def _execute_with_retry(
    stage_cls: type[GenerationStage],
    cfg: SceneConfig,
    choice: str,
    *,
    max_attempts: int = DEFAULT_STAGE_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
) -> SceneConfig | None:
    """Execute a stage with retry. Use -1 for max_attempts to retry until success."""
    attempt = 0
    last_exc: Exception | None = None
    while max_attempts == -1 or attempt < max_attempts:
        attempt += 1
        try:
            stage = stage_cls(cfg)
            out_cfg = stage.execute(choice)
            if out_cfg is not None:
                return out_cfg
            last_exc = RuntimeError(
                f"{stage_cls.__name__} returned None with choice '{choice}'"
            )
        except Exception as exc:
            last_exc = exc
        if (max_attempts == -1 or attempt < max_attempts) and retry_delay > 0:
            time.sleep(retry_delay)
    LOGGER.info(
        "[RandomGen] %s failed after %s attempt(s): %s",
        stage_cls.__name__,
        attempt,
        last_exc,
    )
    return None


def _choose_pick_category(
    counts: dict[str, int],
    generator: SceneConfigGenerator,
) -> str:
    choices = list(generator.PICK_CANDIDATES.keys())
    return _weighted_choice(choices, counts)


def generate_random_scene(
    idx: int,
    out_dir: Path,
    choice_stats: dict[str, dict[str, int]] | None = None,
    stage_attempts: int = DEFAULT_STAGE_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
) -> Path | None:
    """
    Randomly sample all stages to produce one full scene.
    Output to <out_dir>/<idx:05d>.yaml
    """
    # --- Stage0
    generator = SceneConfigGenerator()
    stage0_configs: list[SceneConfig] = generator.generate_batch_configs()
    if not stage0_configs:
        raise RuntimeError("Stage0 generator produced no configs")
    if choice_stats is not None:
        pick_counts = choice_stats.setdefault(_PICK_KEY, {})
        pick_choice = _choose_pick_category(pick_counts, generator)
        candidates = [c for c in stage0_configs if c.pick_category == pick_choice]
        cfg = random.choice(candidates) if candidates else random.choice(stage0_configs)
        pick_counts[pick_choice] = pick_counts.get(pick_choice, 0) + 1
    else:
        cfg = random.choice(stage0_configs)

    # --- Stage 1..N (each independently random)
    stages: list[type[GenerationStage]] = [
        TablePlacementStage,
        ShelfPlacementStage,
        FloorDecoPlacementStage,
    ]
    for stage_cls in stages:
        stage = stage_cls(cfg)
        choices = list(stage.get_choices())
        if not choices:
            continue  # skip empty stage
        choice_counts = None
        if choice_stats is not None:
            choice_counts = choice_stats.setdefault(stage_cls.__name__, {})
            choice = _weighted_choice(choices, choice_counts)
        else:
            choice = random.choice(choices)
        cfg_next = _execute_with_retry(
            stage_cls,
            cfg,
            choice,
            max_attempts=stage_attempts,
            retry_delay=retry_delay,
        )
        if cfg_next is None:
            LOGGER.info(
                "[RandomGen] %s failed; skip scene %s", stage_cls.__name__, idx
            )
            return None
        if choice_counts is not None:
            choice_counts[choice] = choice_counts.get(choice, 0) + 1
        cfg = cfg_next

    # --- Make filename (five-digit, leading zeros)
    out_path = out_dir / f"{idx:05d}.yaml"
    if out_path.exists():
        LOGGER.info("[RandomGen] skip existing file %s", out_path)
        return None

    # --- Save result
    payload = cfg.raw_config
    existing_meta = payload.get("meta", {})
    if not isinstance(existing_meta, dict):
        existing_meta = {}
    payload["meta"] = {
        **existing_meta,
        "idx": idx,
        "category_id": cfg.get_category_id(),
        "stage_info": cfg.stage_info,
    }
    dump_yaml_ordered(payload, out_path)
    LOGGER.info("[RandomGen] wrote %s", out_path)
    return out_path


def generate_random_serial(
    num: int,
    out_dir: Path | str = "data/random_scenesi/gen_4",
    stage_attempts: int = DEFAULT_STAGE_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    start_idx: int = 0,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_idxs = set()
    for p in out_dir.glob("*.yaml"):
        stem = p.stem
        if len(stem) == 5 and stem.isdigit():
            existing_idxs.add(int(stem))
    if existing_idxs:
        print(f"[RandomGen] Found {len(existing_idxs)} existing scenes, will skip them.")

    choice_stats: dict[str, dict[str, int]] = {}
    for i in range(start_idx, start_idx + num):
        if i in existing_idxs:
            print(f"[RandomGen] skip existing idx {i:05d}")
            continue
        try:
            generate_random_scene(
                i,
                out_dir,
                choice_stats=choice_stats,
                stage_attempts=stage_attempts,
                retry_delay=retry_delay,
            )
        except Exception as e:
            LOGGER.info("[RandomGen] Failed at %s: %s", i, e)
            traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Randomly generate shelf/table/floor scenes."
    )
    parser.add_argument(
        "--num",
        type=int,
        default=5000,
        help="Number of scenes to generate.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/random_scenes",
        help="Output directory for generated scenes.",
    )
    parser.add_argument(
        "--stage-attempts",
        type=int,
        default=DEFAULT_STAGE_ATTEMPTS,
        help="Max attempts per stage before giving up.",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=DEFAULT_RETRY_DELAY,
        help="Delay (seconds) between stage retries.",
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Starting scene id (inclusive).",
    )

    args = parser.parse_args()
    generate_random_serial(
        num=args.num,
        out_dir=args.out_dir,
        stage_attempts=args.stage_attempts,
        retry_delay=args.retry_delay,
        start_idx=args.start_idx,
    )
