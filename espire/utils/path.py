"""Path configuration utilities for the Espire simulation framework.

This module provides centralized path management for framework components,
including simulation assets, configuration files, robot descriptions, and
external resources. Uses pathlib for robust cross-platform path handling.

Key functions:
- get_root_path: Project root directory
- get_simulation_path: Simulation module directory
- get_assets_path: Simulation assets directory
- get_default_config_path: Default configuration directory
- get_generated_config_path: Generated configuration directory
- get_robots_path: Robot description files
- get_curobo_robot_path: cuRobo robot configurations

Usage:
    >>> from espire.utils.path import get_default_config_path, get_assets_path
    >>> config_dir = get_default_config_path()
    >>> assets_dir = get_assets_path()
    >>> robot_path = get_curobo_robot_path()

Features:
- Cross-platform path handling with pathlib
- Automatic path resolution relative to module location
- Support for external configuration file linking
- cuRobo integration with fallback path resolution
"""

import os
import shutil
from pathlib import Path
from typing import Final


PROJECT_DATA_DIRNAME: Final[str] = "data"
RUNTIME_DIRNAME: Final[str] = "runtime"
RUNTIME_CONFIG_DIRNAME: Final[str] = "config"
DEFAULT_CONFIG_DIRNAME: Final[str] = "config"


def get_root_path() -> Path:
    """Get the root directory of the ESR project.

    Returns the absolute path to the project root directory, which is
    three levels above this module's location (espire/utils/).

    Returns:
        Path: Absolute path to project root directory

    Note:
        Uses Path(__file__).parent.parent.parent to navigate from
        espire/utils/path.py to the project root.

    Example:
        >>> root = get_root_path()
        >>> print(root)  # /path/to/espire
    """
    path = Path(__file__).parent.parent.parent
    return path


def get_simulation_path() -> Path:
    """Get the simulation module directory.

    Returns the absolute path to the simulation directory within
    the project structure.

    Returns:
        Path: Absolute path to simulation directory

    Note:
        Simulation directory contains environment definitions,
        object models, utilities, and core simulation components.

    Example:
        >>> sim_path = get_simulation_path()
        >>> print(sim_path)  # /path/to/espire/simulation
    """
    path = get_root_path() / "espire" / "simulation"
    return path


def get_data_path() -> Path:
    """Get the data directory for storing datasets and logs.

    Returns the absolute path to the data directory within
    the project structure.

    Returns:
        Path: Absolute path to data directory

    Note:
        Data directory contains datasets, logs, and other data files.

    Example:
        >>> data_path = get_data_path()
        >>> print(data_path)  # /path/to/espire/data
    """
    path = get_root_path() / "espire" / "data"
    return path


def get_assets_path() -> Path:
    """Get the simulation assets directory.

    Returns the absolute path to the assets directory containing
    USD models, textures, robot descriptions, and other resources.

    Returns:
        Path: Absolute path to assets directory

    Note:
        Assets directory contains:
        - robots/: Robot USD models and configurations
        - environments/: Environment and object models
        - textures/: Material textures and images
        - Other simulation resources

    Example:
        >>> assets = get_assets_path()
        >>> print(assets)  # /path/to/espire/data/assets
    """
    path = get_data_path() / "assets"
    return path


_CONFIG_SYNCED = False


def get_project_data_path() -> Path:
    """Get the project-level release data directory."""
    return get_root_path() / PROJECT_DATA_DIRNAME


def get_runtime_path() -> Path:
    """Get the project-level runtime output/cache directory."""
    path = get_project_data_path() / RUNTIME_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_generated_config_path() -> Path:
    """
    Get the runtime Hydra configuration directory.

    On the first call, synchronize the default config directory to the generated
    config directory. Existing files will be overwritten if they differ from the source.

    Returns:
        Path: Absolute path to the runtime Hydra config directory
    """
    global _CONFIG_SYNCED
    dst = get_runtime_path() / RUNTIME_CONFIG_DIRNAME
    if _CONFIG_SYNCED:
        return dst

    src = get_default_config_path()
    dst.mkdir(parents=True, exist_ok=True)

    for item in src.iterdir():
        dst_item = dst / item.name
        if item.is_dir():
            # If directory exists, recursively copy and overwrite files
            if not dst_item.exists():
                shutil.copytree(item, dst_item)
            else:
                for sub_item in item.rglob("*"):
                    relative_path = sub_item.relative_to(item)
                    target_path = dst_item / relative_path
                    if sub_item.is_dir():
                        target_path.mkdir(exist_ok=True)
                    else:
                        shutil.copy2(sub_item, target_path)  # Overwrite if exists
        else:
            shutil.copy2(item, dst_item)  # Overwrite if exists

    _CONFIG_SYNCED = True
    return dst


def get_default_config_path() -> Path:
    """Get the default configuration directory for config templates."""
    path = get_data_path() / DEFAULT_CONFIG_DIRNAME
    return path


def get_robots_path() -> Path:
    """Get the robot description files directory.

    Returns the absolute path to the robots directory containing
    USD models, URDF files, and robot configurations.

    Returns:
        Path: Absolute path to robots directory

    Note:
        Robots directory contains:
        - Robot USD models for Isaac Sim
        - URDF/SDF files for physics simulation
        - Robot configuration files
        - End-effector descriptions

    Example:
        >>> robots = get_robots_path()
        >>> print(robots)  # /path/to/ESR/simulation/assets/robots
    """
    path = get_assets_path() / "robots"
    return path


def get_curobo_robot_path() -> Path:
    """Get the cuRobo robot configuration path with fallback support.

    Attempts to get robot configurations from the cuRobo package,
    with fallback to environment variable if cuRobo is not available.

    Returns:
        Path: Path to cuRobo robot configurations

    Raises:
        ImportError: If cuRobo is not available and CUROBO_PATH env var is not set

    Note:
        Primary method uses cuRobo's built-in get_robot_configs_path().
        Fallback method uses CUROBO_PATH environment variable pointing
        to cuRobo installation directory.

    Example:
        >>> curobo_path = get_curobo_robot_path()
        >>> print(curobo_path)  # /path/to/curobo/content/configs/robot
    """
    try:
        from curobo.util_file import get_robot_configs_path

        return get_robot_configs_path()
    except ImportError:
        curobo_root = os.environ.get("CUROBO_PATH")
        if not curobo_root:
            raise ImportError(
                "CUROBO_PATH is not set and cuRobo is not available."
            )
        path = Path(curobo_root)
        path = path / "content" / "configs" / "robot"
        return path


def prepare_scene_tmp(scene_yaml_path: str | Path, tmp_name: str = "tmp.yaml") -> str:
    """Prepare a temporary scene configuration file for Hydra loading.

    Copies the scene YAML configuration to a temporary location and returns
    the configuration name for Hydra initialization. This allows dynamic
    scene configuration without modifying the original files.

    Args:
        scene_yaml_path: Path to the source scene configuration file
        tmp_name: Name for the temporary configuration file

    Returns:
        str: Configuration name (without .yaml extension) for Hydra

    Note:
        The temporary file is created in the generated config directory
        and can be used with Hydra's compose() function.
    """
    dest_path = get_generated_config_path() / tmp_name
    shutil.copy(scene_yaml_path, dest_path)
    return dest_path.stem


def resolve_config_for_robot(config_path: str | Path) -> str:
    """Resolve configuration file paths by substituting placeholders.

    Reads a configuration file and replaces the '<proj_path>' placeholder
    with the actual simulation project path. If any substitutions are made,
    creates a new resolved configuration file under data/runtime/config/.robot/.

    Args:
        config_path: Path to the original configuration file

    Returns:
        Path to the resolved configuration file (either original or new)

    Note:
        The function preserves the original file if no substitutions are needed.
        Modified files are written under data/runtime/config/.robot/ with the
        same filename.
        The '<proj_path>' placeholder is replaced with the absolute path
        to the data directory.
    """
    config_path = Path(config_path)
    new_config_path: Path | str = config_path

    with open(config_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    is_dirty = False
    for i, line in enumerate(lines):
        if "<proj_path>" in line:
            lines[i] = line.replace("<proj_path>", get_data_path().as_posix())
            is_dirty = True

    if is_dirty:
        resolved_dir = get_generated_config_path() / ".robot"
        resolved_dir.mkdir(parents=True, exist_ok=True)
        new_config_path = resolved_dir / config_path.name
        with open(new_config_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    return str(new_config_path)
