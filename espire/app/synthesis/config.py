"""Scene synthesis config payloads and generators."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import random
from typing import Any, Literal, TypeAlias
from espire.simulation.utils.asset import AssetLoader
from espire.utils.path import get_generated_config_path


PickCategory: TypeAlias = Literal["less", "medium", "more"]
PlaceCategory: TypeAlias = Literal["panel", "cell", "mixed"]


@dataclass
class SceneConfig:
    """Configuration payload for a single synthesized scene."""

    pick_category: PickCategory
    num_books: int
    place_category: PlaceCategory
    shelf_id: str
    raw_config: dict[str, Any]
    available_book_list: list[tuple[str, str]]
    placed_books: int = 0
    stage_info: dict[str, str] = field(default_factory=dict)

    def get_category_id(self) -> str:
        """Build a stable category identifier.

        Returns:
            Category id string for logging and caching.
        """
        return f"PICK:{self.pick_category}|PLACE:{self.place_category}"

    def copy(self, **overrides) -> "SceneConfig":
        """Copy the scene config with field overrides.

        Args:
            **overrides: Field overrides applied to the copied config.

        Returns:
            Copied scene config with the requested overrides.
        """
        return deepcopy(replace(self, **overrides))

    def to_dict(self) -> dict:
        """Convert the config to a JSON-serializable dictionary.

        Returns:
            Dictionary form of the scene config.
        """
        d = asdict(self)
        # convert tuple list to list of lists for JSON
        d["available_book_list"] = [list(t) for t in self.available_book_list]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "SceneConfig":
        """Rebuild a scene config from serialized data.

        Args:
            data: Dictionary produced by ``to_dict()``.

        Returns:
            Reconstructed scene config.
        """
        # restore tuples
        abl = data.get("available_book_list", [])
        data["available_book_list"] = [tuple(x) for x in abl]
        return cls(**data)

    def get_hash_dict(self) -> dict:
        """Build the minimal cache signature for this config.

        Returns:
            Dictionary used as the config hash signature.
        """
        d = {
            "category_id": self.get_category_id(),
            "stage_info": self.stage_info,
        }
        return d


class SceneConfigGenerator:
    """Generate randomized SceneConfig instances."""

    PICK_CANDIDATES: dict[PickCategory, tuple[int, int]] = {
        # Keep "less" fixed at 2 books: 1-book scenes are too easy.
        "less": (2, 2),
        "medium": (3, 5),
        "more": (6, 8),
    }

    PLACE_CANDIDATE_KEYS: set[PlaceCategory] = {"panel", "cell", "mixed"}

    @staticmethod
    def _get_place_candidates(key: PlaceCategory) -> list[str]:
        search_root = get_generated_config_path() / "shelf" / key
        return [yaml_file.stem for yaml_file in search_root.glob("*.yaml")]

    @staticmethod
    def _get_layout_sides() -> list[str]:
        search_root = get_generated_config_path() / "scene"
        return [
            yaml_file.stem
            for yaml_file in search_root.glob("*.yaml")
            if yaml_file.stem != "default"
        ]

    def __init__(self):
        """Load available placement and layout candidates."""
        self.place_candidates = {}
        for key in self.PLACE_CANDIDATE_KEYS:
            self.place_candidates[key] = self._get_place_candidates(key)
        self.layout_sides = self._get_layout_sides()

    def generate_batch_configs(self) -> list[SceneConfig]:
        """Generate one config for each pick/place category combination.

        Returns:
            Generated scene configs covering the batch combinations.
        """
        results = []
        book_list = AssetLoader.get_book_list()
        for pick_cat in self.PICK_CANDIDATES:
            book_num = random.randint(*self.PICK_CANDIDATES[pick_cat])
            for place_cat in self.PLACE_CANDIDATE_KEYS:
                shelf_id = random.choice(self.place_candidates[place_cat])
                side = random.choice(self.layout_sides)
                shuffled_books = book_list[:]
                random.shuffle(shuffled_books)
                raw_config = {
                    "defaults": [
                        {"scene": side},
                        {f"shelf/{place_cat}@scene.bookshelf": shelf_id},
                        "_self_",
                    ],
                }
                results.append(
                    SceneConfig(
                        pick_category=pick_cat,
                        num_books=book_num,
                        place_category=place_cat,
                        shelf_id=shelf_id,
                        raw_config=raw_config,
                        available_book_list=shuffled_books,
                    )
                )
        return results

    def generate_single_config(self) -> SceneConfig:
        """Generate one randomized scene config.

        Returns:
            Randomized scene config instance.
        """
        pick_cat = random.choice(list(self.PICK_CANDIDATES.keys()))
        book_num = random.randint(*self.PICK_CANDIDATES[pick_cat])
        place_cat = random.choice(list(self.PLACE_CANDIDATE_KEYS))
        shelf_id = random.choice(self.place_candidates[place_cat])
        side = random.choice(self.layout_sides)
        book_list = AssetLoader.get_book_list()
        random.shuffle(book_list)
        raw_config = {
            "defaults": [
                {"scene": side},
                {f"shelf/{place_cat}@scene.bookshelf": shelf_id},
                "_self_",
            ],
        }
        return SceneConfig(
            pick_category=pick_cat,
            num_books=book_num,
            place_category=place_cat,
            shelf_id=shelf_id,
            raw_config=raw_config,
            available_book_list=book_list,
        )


class SimpleConfigManager:
    """Simple configuration manager for testing."""

    def __init__(self):
        """Initialize the lightweight config manager for tests."""
        self.generator = SceneConfigGenerator()

    def get_default_configs(self, num_configs: int) -> list[SceneConfig]:
        """Get default configurations for testing."""
        configs = []
        for _ in range(num_configs):
            configs.append(self.generator.generate_single_config())
        return configs

    def validate_config(self, config: SceneConfig) -> bool:
        """Validate a configuration."""
        return config.num_books > 0

    def get_config_stats(self, configs: list[SceneConfig]) -> dict[str, Any]:
        """Get statistics about configurations."""
        if not configs:
            return {}

        pick_categories = [cfg.pick_category for cfg in configs]
        place_categories = [cfg.place_category for cfg in configs]
        book_counts = [cfg.num_books for cfg in configs]

        return {
            "total_configs": len(configs),
            "pick_category_distribution": {
                cat: pick_categories.count(cat) for cat in set(pick_categories)
            },
            "place_category_distribution": {
                cat: place_categories.count(cat) for cat in set(place_categories)
            },
            "avg_books_per_scene": sum(book_counts) / len(book_counts),
            "min_books": min(book_counts),
            "max_books": max(book_counts),
        }

    def create_test_config(self) -> SceneConfig:
        """Create a simple test configuration."""
        return self.generator.generate_single_config()
