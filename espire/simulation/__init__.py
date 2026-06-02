"""Simulation entry point for Isaac Sim initialization."""

import os

# Import before Isaac prepends bundled packages that shadow venv coverage.
import numba  # noqa: F401
from isaacsim import SimulationApp

from espire.utils.logger import get_logger

LOGGER = get_logger(__name__)

mode = os.getenv("RENDER", "0")
if mode not in ("0", "1", "2", "3"):
    raise ValueError(f"Unsupported RENDER mode: {mode!r}")

# Rendering configuration constants
DEFAULT_SAMPLES_PER_PIXEL = 16
MAX_BOUNCES_ADVANCED = 4
MAX_BOUNCES_FAST = 3

# Increase sampling count for visual reasoning needs and enable denoising in advanced mode
base_cfg = {}

if mode == "0":
    # GUI + Advanced rendering (PathTracing + Denoiser)
    cfg = {
        "samples_per_pixel_per_frame": DEFAULT_SAMPLES_PER_PIXEL,
        "headless": False,
        "renderer": "PathTracing",
        "denoiser": True,  # enable denoising
        "max_bounces": MAX_BOUNCES_ADVANCED,
    }
elif mode == "1":
    # headless + Advanced rendering (PathTracing + Denoiser)
    cfg = {
        "samples_per_pixel_per_frame": DEFAULT_SAMPLES_PER_PIXEL,
        "headless": True,
        "renderer": "PathTracing",
        "denoiser": True,  # enable denoising
        "max_bounces": MAX_BOUNCES_ADVANCED,
    }
elif mode == "2":
    cfg = {
        "samples_per_pixel_per_frame": 1,
        "headless": False,
        "renderer": "RTX",
        "denoiser": False,
        "max_bounces": MAX_BOUNCES_FAST,
    }

else:  # mode == "3"
    # headless + Minimal rendering (RTX, no denoising), only for debugging or quick loops
    cfg = {
        "samples_per_pixel_per_frame": 1,
        "headless": True,
        "renderer": "RTX",
        "denoiser": False,
        "max_bounces": MAX_BOUNCES_FAST,
    }

LOGGER.info("Starting SimulationApp with config: %s", cfg)

simulation_app = SimulationApp(cfg)

def set_carb():
    """Tune Carb/Hydra runtime knobs for smoother simulation rendering."""
    import carb

    # References for Rendering Frame Delay fixes:
    # https://forums.developer.nvidia.com/t/the-simulation-time-is-desynchronized-with-the-playback-time/346839/5
    # https://docs.isaacsim.omniverse.nvidia.com/5.0.0/python_scripting/util_snippets.html
    settings = carb.settings.get_settings()
    settings.set("/app/hydraEngine/waitIdle", True)
    settings.set("/app/updateOrder/checkForHydraRenderComplete", 1000)
    settings.set("/rtx/post/tonemap/filmIso", 800)

    # https://wavegit.mipt.ru/derryx/IsaacLab/-/blob/main/apps/isaaclab.python.rendering.kit
    settings.set("/app/renderer/waitIdle", True)
    # https://forums.developer.nvidia.com/t/physx-simulation-skipping-steps/215568/15
    settings.set("/omni/replicator/asyncRendering", False)

set_carb()
