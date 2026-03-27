import argparse
import os
import shutil
from pathlib import Path

import cv2
from hydra import compose, initialize
from omegaconf import OmegaConf

from espire.utils.path import get_generated_config_path
from espire.simulation.env import StudyRoomEnv
from espire.simulation import simulation_app


def collect_yaml_files(root_dir: str) -> list[str]:
    paths = []
    for root, _, files in os.walk(root_dir):
        for f in files:
            if f.endswith(".yaml"):
                paths.append(os.path.join(root, f))
    return sorted(paths)


def prepare_scene_tmp(
    scene_yaml_path: str, config_path: str, tmp_name: str = "tmp.yaml"
) -> str:
    dest_path = os.path.join(config_path, tmp_name)
    shutil.copy(scene_yaml_path, dest_path)
    print(f"Copied scene config from {scene_yaml_path} to {dest_path}")
    return os.path.splitext(tmp_name)[0]


def load_scene(scene_yaml_path: str, show_robot: bool) -> tuple[StudyRoomEnv, str]:
    config_path = get_generated_config_path().as_posix()
    tmp_name = "tmp_scene_browser.yaml"
    config_name = prepare_scene_tmp(scene_yaml_path, config_path, tmp_name)

    config_rel_path = os.path.relpath(config_path, start=Path(__file__).parent)
    with initialize(config_path=config_rel_path, version_base=None):
        cfg = compose(config_name=config_name)
    cfg = OmegaConf.to_container(cfg)
    assert isinstance(cfg, dict)
    if not show_robot:
        _strip_robot_config(cfg)
    _halve_camera_resolution(cfg)

    env = StudyRoomEnv(cfg)
    return env, tmp_name


def _halve_camera_resolution(cfg_dict: dict) -> None:
    def _halve_cam(cam_cfg: dict) -> None:
        if not isinstance(cam_cfg, dict):
            return
        w = cam_cfg.get("width")
        h = cam_cfg.get("height")
        if isinstance(w, int) and w > 1:
            cam_cfg["width"] = max(1, w // 2)
        if isinstance(h, int) and h > 1:
            cam_cfg["height"] = max(1, h // 2)

    scene_cfg = cfg_dict.get("scene", {})
    cameras = None
    if isinstance(scene_cfg, dict):
        cameras = scene_cfg.get("camera")
    if cameras is None:
        cameras = cfg_dict.get("camera")
    if isinstance(cameras, list):
        for cam in cameras:
            _halve_cam(cam)

    robot_cfg = None
    if isinstance(scene_cfg, dict):
        robot_cfg = scene_cfg.get("robot")
    if robot_cfg is None:
        robot_cfg = cfg_dict.get("robot")
    if isinstance(robot_cfg, dict):
        _halve_cam(robot_cfg.get("wrist_camera", {}))
        _halve_cam(robot_cfg.get("base_camera", {}))


def _strip_robot_config(cfg_dict: dict) -> None:
    scene_cfg = cfg_dict.get("scene")
    if isinstance(scene_cfg, dict) and "robot" in scene_cfg:
        scene_cfg.pop("robot", None)
    cfg_dict.pop("robot_js", None)
    cfg_dict.pop("grasped", None)


def save_camera_view(env: StudyRoomEnv, view_name: str, output_path: str):
    """Capture and save image from a given camera view."""
    obs = env.camera_manager.get_observations([view_name])
    rgba = obs[view_name]["rgba"]
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    cv2.imwrite(f'{output_path}.png', bgr)
    print(f"Saved {view_name} view -> {output_path}.png")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture shelf/table camera views for scene YAML configs."
    )
    parser.add_argument(
        "--scene-root",
        type=Path,
        default=Path("data") / "scenes",
        help="Directory containing scene YAML files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("scene_previews"),
        help="Directory to write captured images.",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Number of initial scene files to skip after sorting.",
    )
    parser.add_argument(
        "--shelf",
        dest="capture_shelf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Capture shelf view (default: on). Use --no-shelf to disable.",
    )
    parser.add_argument(
        "--table",
        dest="capture_table",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Capture table view (default: on). Use --no-table to disable.",
    )
    parser.add_argument(
        "--robot",
        dest="show_robot",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show robot in the view (default: off). Use --robot to enable.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.capture_shelf and not args.capture_table:
        print("Both shelf and table captures are disabled; nothing to do.")
        return

    scene_root = args.scene_root
    config_path = get_generated_config_path().as_posix()
    output_dir = args.output_dir
    output_dir.mkdir(exist_ok=True)

    scene_files = collect_yaml_files(scene_root.as_posix())
    scene_files = scene_files[args.skip :]
    if not scene_files:
        print(f"No scene files found in {scene_root}")
        return

    print(f"Found {len(scene_files)} scene files")

    for idx, scene_path in enumerate(scene_files, 1):
        scene_name = Path(scene_path).stem
        print(f"\n=== [{idx}/{len(scene_files)}] Scene: {scene_name} ===")
        print(f"File: {scene_path}")

        shelf_img = output_dir / f"{scene_name}_shelf.png"
        table_img = output_dir / f"{scene_name}_table.png"
        requested_views = []
        if args.capture_shelf:
            requested_views.append(("shelf", shelf_img))
        if args.capture_table:
            requested_views.append(("table", table_img))

        if requested_views and all(img.exists() for _, img in requested_views):
            view_names = "/".join(name for name, _ in requested_views)
            print(f"Skip {scene_name} ({view_names} view(s) already exist)")
            continue

        env = None
        tmp_name = None

        try:
            env, tmp_name = load_scene(scene_path, show_robot=args.show_robot)

            if args.capture_shelf:
                env.randomize_initial_state_around("shelf")
                save_camera_view(
                    env, "world_view", str(output_dir / f"{scene_name}_shelf")
                )

            if args.capture_table:
                env.randomize_initial_state_around("table")
                save_camera_view(
                    env, "world_view", str(output_dir / f"{scene_name}_table")
                )

        except Exception as e:
            print(f"Error in scene {scene_name}: {e}")

        finally:
            if env is not None:
                env.clear()
            if tmp_name is not None:
                tmp_file = os.path.join(config_path, tmp_name)
                if os.path.exists(tmp_file):
                    os.remove(tmp_file)

    print("\n✅ All scenes processed!")
    simulation_app.close()


if __name__ == "__main__":
    main()
