"""Base stage definitions for synthesis pipelines."""

from typing import Sequence
from abc import ABC
import os
from pathlib import Path
import warnings

import yaml
from hydra import compose, initialize
from omegaconf import OmegaConf

from espire.app.synthesis.config import SceneConfig
from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.study_room import StudyRoomEnv
from espire.utils.path import get_generated_config_path


try:
    from pxr import UsdGeom
    from isaacsim.core.utils.prims import get_prim_at_path
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


class GenerationStage(ABC):
    """Base class for synthesis stages."""

    STR_ID: str | None = None  # must override in subclass

    def __init__(self, config: SceneConfig):
        """Store the config and validate that the subclass defines `STR_ID`."""
        if self.STR_ID is None or not isinstance(self.STR_ID, str):
            raise NotImplementedError(
                f"{self.__class__.__name__} must define class attribute STR_ID"
            )
        self.config = config

    def execute(self, key: str) -> SceneConfig | None:
        """Execute one stage choice.

        Args:
            key: Choice key for the stage execution.

        Returns:
            Scene config produced by this stage, or None on failure.
        """
        self._set_env()
        return self.config

    def _set_env(self, ignore_previous_objects: bool = True) -> StudyRoomEnv:
        """Create environment for configuration."""
        env = get_current_env()
        if env is not None:
            env.clear()

        config_path = get_generated_config_path() / "tmp.yaml"
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(self.config.raw_config, f)
        config_root = os.path.relpath(
            get_generated_config_path(), start=Path(__file__).parent
        )
        with initialize(config_path=config_root, version_base=None):
            cfg = compose(config_name="tmp")
        cfg = OmegaConf.to_container(cfg)
        assert isinstance(cfg, dict)

        env = StudyRoomEnv(cfg, with_planner=False)

        if not ignore_previous_objects:
            if "decorations" in cfg:
                env.set_deco_from_config(cfg["decorations"])
            if "books" in cfg:
                env.set_book_from_config(cfg["books"])

        def set_visibility(prim, visible: bool):
            img = UsdGeom.Imageable(prim)
            if img:
                img.MakeVisible() if visible else img.MakeInvisible()
            for child in prim.GetChildren():
                set_visibility(child, visible)

        set_visibility(get_prim_at_path("/World/Room"), visible=False)

        return env

    def get_choices(self) -> Sequence[str]:
        """Return supported choice keys.

        Returns:
            Sequence of choice keys supported by this stage.
        """
        return []

    def execute_all(self) -> list[SceneConfig]:
        """Execute the stage for every available choice key."""
        warnings.warn(
            "execute_all is deprecated; iterate get_choices() and execute() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        result_configs = []
        for key in self.get_choices():
            result_configs.append(self.execute(key))
        return result_configs
