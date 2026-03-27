"""Floor decoration placement stage for synthesized scenes."""

from copy import deepcopy
from typing import Literal, TypeAlias, Sequence


from espire.app.synthesis.config import SceneConfig
from espire.app.synthesis.placement.decoration import (
    LargeDecorationPlacer,
)
from espire.app.synthesis.stage.base import GenerationStage
from espire.utils.logger import get_logger


FloorDecoChoice: TypeAlias = Literal["directed_behind", "undirected_behind", "directed_facing"]


class FloorDecoPlacementStage(GenerationStage):
    """Place large floor decorations and update the scene config."""

    STR_ID = "on_floor@v1"
    LOGGER = get_logger(__name__)

    _CHOICES = ("directed_behind", "undirected_behind", "directed_facing")

    def get_choices(self) -> Sequence[FloorDecoChoice]:
        """Return supported floor decoration choices.

        Returns:
            Sequence of available floor decoration choices.
        """
        return self._CHOICES

    def execute(self, key: FloorDecoChoice) -> SceneConfig | None:
        """Execute one floor decoration choice.

        Args:
            key: Floor decoration choice to execute.

        Returns:
            Updated scene config on success, or None on failure.
        """
        env = self._set_env()
        new_config = self.config.copy()

        self.LOGGER.info("[FloorDeco] Executing key=%s", key)
        placed_decos: dict[str, dict] = {}

        if key == "directed_behind":
            deco, placed = LargeDecorationPlacer.place_behind_table(
                env, target="directed"
            )
            self.LOGGER.debug(
                "[FloorDeco] directed_behind -> %d items", len(placed)
            )
            if placed:
                placed_decos.update(placed)
        elif key == "undirected_behind":
            deco, placed = LargeDecorationPlacer.place_behind_table(
                env, target="undirected"
            )
            self.LOGGER.debug(
                "[FloorDeco] undirected_behind -> %d items", len(placed)
            )
            if placed:
                placed_decos.update(placed)
        elif key == "directed_facing":
            deco, placed = LargeDecorationPlacer.place_facing_table(env)
            self.LOGGER.debug(
                "[FloorDeco] directed_facing -> %d items", len(placed)
            )
            if placed:
                placed_decos.update(placed)
        else:
            self.LOGGER.warning("[FloorDeco] Unknown key=%s, aborting", key)
            return None

        # Always try shelf-aside decoration
        deco, placed = LargeDecorationPlacer.place_shelf_aside(env)
        self.LOGGER.debug("[FloorDeco] shelf_aside -> %d items", len(placed))
        if placed:
            placed_decos.update(placed)

        if not placed_decos:
            self.LOGGER.warning(
                "[FloorDeco] No decorations placed for key=%s, returning None", key
            )
            return None

        self.LOGGER.info(
            "[FloorDeco] Total decorations placed: %d", len(placed_decos)
        )
        new_config = self._update_config(new_config, key, placed_decos)
        return new_config

    def _update_config(
        self,
        config: SceneConfig,
        choice: str,
        deco_meta: dict,
    ) -> SceneConfig:
        """Return a new SceneConfig variant for this run only."""
        raw_cfg = deepcopy(config.raw_config)

        # Overwrite decorations with the current placement only
        raw_cfg.setdefault("decorations", {}).update(deco_meta)

        new_config = config.copy(raw_config=raw_cfg)

        new_config.stage_info[self.__class__.__name__] = choice
        self.LOGGER.info(
            "[FloorDeco] Updated config (new variant) with %d decorations",
            len(raw_cfg["decorations"]),
        )
        return new_config
