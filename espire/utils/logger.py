"""Project-scoped logging helpers."""

import logging
import sys
from typing import Final

PROJECT_NAMESPACE: Final[str] = "espire"
DEFAULT_FORMAT: Final[str] = "%(asctime)s %(levelname)s %(filename)s:%(lineno)d | %(message)s"
DEFAULT_DATE_FORMAT: Final[str] = "%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """
    Configure logging for the Espire project only.

    Ensures no duplicate or mixed-format outputs.

    Args:
        level: Logging level to apply to the project logger.
    """
    # 1. Clean up root handlers to prevent duplicate/default output
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)

    # 2. Configure our project logger
    logger = logging.getLogger(PROJECT_NAMESPACE)
    logger.setLevel(level)
    logger.propagate = False  # Prevent logs from bubbling to root

    # 3. Reset existing handlers (avoid duplicates on reload)
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(fmt=DEFAULT_FORMAT, datefmt=DEFAULT_DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger under the Espire namespace.

    Args:
        name: Optional module suffix appended to the project namespace.

    Returns:
        Logger instance scoped to the requested namespace.
    """
    full_name = f"{PROJECT_NAMESPACE}.{name}" if name else PROJECT_NAMESPACE
    return logging.getLogger(full_name)


# Safe initialization
configure_logging()
