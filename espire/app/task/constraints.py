"""Constraint normalization helpers for task generation and execution."""

from __future__ import annotations

from typing import Iterable
import random
import re

_PLACE_ANGLE_TOKEN = "<place_angle>"
_PLACE_ANGLE_PATTERN = re.compile(r"^<place_angle>=(\d+(?:\.\d+)?)$")
_TILT_ANGLE_MIN = 10.0
_TILT_ANGLE_MAX = 80.0


def _sample_place_angle(rng: random.Random | None = None) -> float:
    r = rng or random
    return round(r.uniform(_TILT_ANGLE_MIN, _TILT_ANGLE_MAX), 1)


def extract_place_angle(constraints: Iterable[str]) -> float | None:
    """Extract the first explicit ``place_angle`` value from constraints.

    Args:
        constraints: Constraint tokens to scan.

    Returns:
        Parsed place angle in degrees, or ``None`` when absent.
    """
    for c in constraints:
        match = _PLACE_ANGLE_PATTERN.match(str(c))
        if match:
            return float(match.group(1))
    return None


def normalize_place_constraints(
    constraints: list[str],
    *,
    rng: random.Random | None = None,
) -> tuple[list[str], float | None]:
    """Normalize place constraints and materialize ``<place_angle>`` tokens.

    Args:
        constraints: Constraint tokens to normalize.
        rng: Optional random generator for angle sampling.

    Returns:
        Normalized constraints and the resolved place angle.
    """
    angle = extract_place_angle(constraints)
    needs_angle = any(str(c) == _PLACE_ANGLE_TOKEN for c in constraints)
    if angle is None and needs_angle:
        angle = _sample_place_angle(rng)

    normalized: list[str] = []
    for c in constraints:
        if c == _PLACE_ANGLE_TOKEN and angle is not None:
            normalized.append(f"{_PLACE_ANGLE_TOKEN}={angle:.1f}")
        else:
            normalized.append(c)
    return normalized, angle


def normalize_place_pose_token(
    token: str,
    *,
    angle: float | None = None,
    rng: random.Random | None = None,
) -> tuple[str, float | None]:
    """Normalize a single place-pose token.

    Args:
        token: Constraint token to normalize.
        angle: Optional previously resolved place angle.
        rng: Optional random generator for angle sampling.

    Returns:
        Normalized token and the resolved place angle.
    """
    match = _PLACE_ANGLE_PATTERN.match(token)
    if match:
        if angle is None:
            angle = float(match.group(1))
        return token, angle
    if token == _PLACE_ANGLE_TOKEN:
        if angle is None:
            angle = _sample_place_angle(rng)
        return f"{_PLACE_ANGLE_TOKEN}={angle:.1f}", angle
    return token, angle
