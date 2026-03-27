"""Semantic helpers for interpreting place-pose constraints."""

from __future__ import annotations

import math
import re

_PLACE_ANGLE_PATTERN = re.compile(r"^<place_angle>=(\d+(?:\.\d+)?)$")
_POSE_TOL_DEG = 10.0
_VERTICAL_MAX_DEG = 10.0
_HORIZONTAL_MIN_DEG = 80.0
_HORIZONTAL_MAX_DEG = 100.0


def canonicalize_place_pose_constraint(constraint: str) -> str:
    """Canonicalize a place-pose constraint token.

    Args:
        constraint: Raw place-pose constraint token.

    Returns:
        Canonicalized constraint token.
    """
    c = str(constraint).strip()
    if c == "tilt":
        return "tilted"
    return c


def parse_place_angle_constraint(constraint: str) -> float | None:
    """Parse a ``<place_angle>=x`` constraint.

    Args:
        constraint: Raw place-pose constraint token.

    Returns:
        Parsed angle in degrees, or ``None`` when not angle-based.
    """
    match = _PLACE_ANGLE_PATTERN.match(canonicalize_place_pose_constraint(constraint))
    if not match:
        return None
    return float(match.group(1))


def is_place_pose_constraint(constraint: str) -> bool:
    """Check whether a token is a recognized place-pose constraint.

    Args:
        constraint: Raw constraint token.

    Returns:
        ``True`` when the token is supported, otherwise ``False``.
    """
    c = canonicalize_place_pose_constraint(constraint)
    if c in ("any", "vertical", "horizontal", "tilted"):
        return True
    return parse_place_angle_constraint(c) is not None


def place_pose_error_deg(angle_to_world_z_deg: float, constraint: str) -> float:
    """Compute the angular error for a place-pose constraint.

    Args:
        angle_to_world_z_deg: Measured angle to the world Z axis in degrees.
        constraint: Place-pose constraint token.

    Returns:
        Distance to satisfaction in degrees.
    """
    angle = float(angle_to_world_z_deg)
    c = canonicalize_place_pose_constraint(constraint)
    if c == "any":
        return 0.0
    if c == "vertical":
        return max(0.0, angle - _VERTICAL_MAX_DEG)
    if c == "horizontal":
        if angle < _HORIZONTAL_MIN_DEG:
            return _HORIZONTAL_MIN_DEG - angle
        if angle > _HORIZONTAL_MAX_DEG:
            return angle - _HORIZONTAL_MAX_DEG
        return 0.0
    if c == "tilted":
        if angle <= _VERTICAL_MAX_DEG:
            return _VERTICAL_MAX_DEG - angle
        if _HORIZONTAL_MIN_DEG <= angle <= _HORIZONTAL_MAX_DEG:
            return min(angle - _HORIZONTAL_MIN_DEG, _HORIZONTAL_MAX_DEG - angle)
        return 0.0
    target = parse_place_angle_constraint(c)
    if target is None:
        return math.inf
    return max(0.0, abs(angle - target) - _POSE_TOL_DEG)


def match_place_pose_constraint(angle_to_world_z_deg: float, constraint: str) -> bool:
    """Check whether an angle satisfies a place-pose constraint.

    Args:
        angle_to_world_z_deg: Measured angle to the world Z axis in degrees.
        constraint: Place-pose constraint token.

    Returns:
        ``True`` when the angle satisfies the constraint, otherwise ``False``.
    """
    return place_pose_error_deg(angle_to_world_z_deg, constraint) <= 0.0
