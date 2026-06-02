"""Load one Espire scene YAML and keep an Isaac Sim GUI window alive."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import hydra
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from espire.utils.path import get_generated_config_path, prepare_scene_tmp


def load_scene(scene_path: Path, study_room_env_cls) -> tuple[object, Path]:
    print("[scene-gui] preparing runtime config", flush=True)
    config_dir = get_generated_config_path()
    config_name = prepare_scene_tmp(scene_path, "tmp_scene_gui.yaml")

    print(f"[scene-gui] hydra config_dir={config_dir}", flush=True)
    GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(
        config_dir=config_dir.absolute().as_posix(),
        version_base=None,
    ):
        cfg = hydra.compose(config_name=config_name)

    print("[scene-gui] hydra compose done", flush=True)
    cfg_dict = OmegaConf.to_container(cfg)
    assert isinstance(cfg_dict, dict)

    scene_cfg = cfg_dict.get("scene")
    if isinstance(scene_cfg, dict):
        scene_cfg.pop("robot", None)
    cfg_dict.pop("robot_js", None)
    cfg_dict.pop("grasped", None)

    print("[scene-gui] constructing StudyRoomEnv", flush=True)
    return study_room_env_cls(cfg_dict), config_dir / "tmp_scene_gui.yaml"


def main() -> int:
    scene_path = Path(sys.argv[1]).resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"scene YAML not found: {scene_path}")

    sys.argv = [sys.argv[0]]

    from espire.simulation import simulation_app
    from espire.simulation.env import StudyRoomEnv

    print(f"[scene-gui] loading {scene_path}", flush=True)
    env = None
    tmp_path = None
    try:
        env, tmp_path = load_scene(scene_path, StudyRoomEnv)
        print("[scene-gui] loaded; close the window or press Ctrl-C to stop", flush=True)
        while simulation_app.is_running():
            env.step()
    except KeyboardInterrupt:
        print("\n[scene-gui] interrupted", flush=True)
    except BaseException:
        print("[scene-gui] failed while loading scene", flush=True)
        traceback.print_exc()
        return 1
    finally:
        if env is not None:
            env.clear()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
