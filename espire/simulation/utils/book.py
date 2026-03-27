"""Book-related utilities and helpers for the ESR simulation framework.

This module provides utilities for:
- Book object creation and management
- Book placement and arrangement algorithms
- Book properties and metadata handling
- Book interaction and manipulation helpers

Note: This module is currently under development and may contain incomplete functionality.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from espire.simulation.env.object.book import Book, BookFace


def get_current_face_normal(book: Book, face: BookFace) -> np.ndarray:
    """Get the normal vector of a book face in world coordinates.

    Args:
        book: Book object
        face: BookFace enum value

    Returns:
        3D normal vector as numpy array
    """
    orientation = book.prim.get_world_pose()[1]
    rotation = R.from_quat(orientation, scalar_first=True)
    face_normal = rotation.apply(book.get_face_normal(face))
    return face_normal


def get_current_face_center(book: Book, face: BookFace) -> np.ndarray:
    """Get the center point of a book face in world coordinates.

    Args:
        book: Book object
        face: BookFace enum value

    Returns:
        3D center position as numpy array
    """
    position = book.prim.get_world_pose()[0]
    normal = get_current_face_normal(book, face)
    match face:
        case BookFace.FRONT_COVER | BookFace.BACK_COVER:
            distance = book.thickness / 2
        case BookFace.TOP_EDGE | BookFace.BOTTOM_EDGE:
            distance = book.height / 2
        case BookFace.SPINE | BookFace.FORE_EDGE:
            distance = book.width / 2
    face_center = position + normal * distance
    return face_center


def get_facing_extent(book: Book, facing_face: BookFace, up_face: BookFace):
    """Get the extent dimensions for a book in a specific facing orientation.

    Args:
        book: Book object
        facing_face: The face that is facing forward
        up_face: The face that is oriented upward

    Returns:
        tuple of (width, height) dimensions for the facing orientation
    """
    d = {
        (BookFace.FRONT_COVER, BookFace.TOP_EDGE): (book.width, book.height),
        (BookFace.FRONT_COVER, BookFace.BOTTOM_EDGE): (book.width, book.height),
        (BookFace.FRONT_COVER, BookFace.SPINE): (book.height, book.width),
        (BookFace.FRONT_COVER, BookFace.FORE_EDGE): (book.height, book.width),
        (BookFace.BACK_COVER, BookFace.TOP_EDGE): (book.width, book.height),
        (BookFace.BACK_COVER, BookFace.BOTTOM_EDGE): (book.width, book.height),
        (BookFace.BACK_COVER, BookFace.SPINE): (book.height, book.width),
        (BookFace.BACK_COVER, BookFace.FORE_EDGE): (book.height, book.width),
        (BookFace.TOP_EDGE, BookFace.FRONT_COVER): (book.width, book.thickness),
        (BookFace.TOP_EDGE, BookFace.BACK_COVER): (book.width, book.thickness),
        (BookFace.TOP_EDGE, BookFace.SPINE): (book.thickness, book.width),
        (BookFace.TOP_EDGE, BookFace.FORE_EDGE): (book.thickness, book.width),
        (BookFace.BOTTOM_EDGE, BookFace.FRONT_COVER): (book.width, book.thickness),
        (BookFace.BOTTOM_EDGE, BookFace.BACK_COVER): (book.width, book.thickness),
        (BookFace.BOTTOM_EDGE, BookFace.SPINE): (book.thickness, book.width),
        (BookFace.BOTTOM_EDGE, BookFace.FORE_EDGE): (book.thickness, book.width),
        (BookFace.SPINE, BookFace.FRONT_COVER): (book.height, book.thickness),
        (BookFace.SPINE, BookFace.BACK_COVER): (book.height, book.thickness),
        (BookFace.SPINE, BookFace.TOP_EDGE): (book.thickness, book.height),
        (BookFace.SPINE, BookFace.BOTTOM_EDGE): (book.thickness, book.height),
        (BookFace.FORE_EDGE, BookFace.FRONT_COVER): (book.height, book.thickness),
        (BookFace.FORE_EDGE, BookFace.BACK_COVER): (book.height, book.thickness),
        (BookFace.FORE_EDGE, BookFace.TOP_EDGE): (book.thickness, book.height),
        (BookFace.FORE_EDGE, BookFace.BOTTOM_EDGE): (book.thickness, book.height),
    }

    return d[(facing_face, up_face)]


def get_facing_depth(book: Book, facing_face: BookFace):
    """Get the depth dimension for a book face when it's facing forward.

    Args:
        book: Book object
        facing_face: The face that is facing forward

    Returns:
        Depth dimension (thickness of the facing face)
    """
    d = {
        BookFace.FRONT_COVER: book.thickness,
        BookFace.BACK_COVER: book.thickness,
        BookFace.TOP_EDGE: book.height,
        BookFace.BOTTOM_EDGE: book.height,
        BookFace.FORE_EDGE: book.width,
        BookFace.SPINE: book.width,
    }

    return d[facing_face]


def xy_aabb_size_from_rot(rot: R, H: float, W: float, T: float) -> tuple[float, float]:
    """Calculate AABB width and height on world XY plane given book dimensions and rotation.

    This function computes the axis-aligned bounding box dimensions for a book
    projected onto the world XY plane, accounting for the book's orientation.

    Args:
        rot: scipy Rotation object representing book orientation
        H: Book height dimension (X-axis)
        W: Book width dimension (Y-axis)
        T: Book thickness dimension (Z-axis)

    Returns:
        tuple of (width_xy, height_xy) representing AABB dimensions on XY plane
    """
    M = rot.as_matrix()  # if hasattr(rot, "as_matrix") else np.asarray(rot)
    rx, ry, rz = M[:, 0], M[:, 1], M[:, 2]
    return (
        abs(rx[0]) * H + abs(ry[0]) * W + abs(rz[0]) * T,  # width along world X
        abs(rx[1]) * H + abs(ry[1]) * W + abs(rz[1]) * T,  # height along world Y
    )

