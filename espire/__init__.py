"""Espire package initialization.

Sets a few environment variables to keep logs quiet and to disable optional
torch compile behavior for cuRobo when running under the package.
"""

import os
from typing import Final

ENV_HYDRA_JOB_LOGGING: Final[str] = "HYDRA_JOB_LOGGING"
ENV_CUROBO_TORCH_COMPILE: Final[str] = "CUROBO_TORCH_COMPILE"

os.environ[ENV_HYDRA_JOB_LOGGING] = "disabled"
os.environ[ENV_CUROBO_TORCH_COMPILE] = "0"
