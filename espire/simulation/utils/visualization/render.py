
"""Segmentation rendering helpers for observation overlays."""

import cv2
import numpy as np
import re
from espire.utils.logger import get_logger

# Rendering constants
DEFAULT_ALPHA = 0.5
DEFAULT_RGB_COLOR = (255, 0, 0)  # Red
BOX_LINE_THICKNESS = 2
BORDER_OFFSET = 1


def build_single_label_map(
    id_to_label_dict, *, sep_pattern=r"[,\s;/|]+"
):  # Can split with comma/space/semicolon/slash/vertical bar
    """Build a label-to-id mapping by splitting compound labels."""
    raw_label_to_id = {v["class"]: int(k) for k, v in id_to_label_dict.items()}

    single = {}
    for combo, seg_id in raw_label_to_id.items():
        for lbl in filter(None, re.split(sep_pattern, combo)):
            single[lbl] = seg_id
    return single


def render_segmentation_from_obs(
    obs: dict,
    target_labels: list[str],
    colors: list[tuple[int, int, int]] | None = None,
    alpha: float = DEFAULT_ALPHA,
    anno_mode: list[str] = ["Mask"],
    rgb_color: tuple[int, int, int] = DEFAULT_RGB_COLOR,  # Red
) -> np.ndarray:
    """
    Render selected segmentation labels on RGBA image from obs dict.

    Args:
        obs: dict with keys ["rgba", "segmentation"]
        target_labels: list of label names to render
        colors: RGB color per label (same order as target_labels)
        alpha: transparency for mask overlay
        anno_mode: list including any of "Mask", "Box", "Mark"
        default_color: fallback color for missing entries

    Returns:
        RGBA image (H, W, 4) with overlays
    """
    if 'rgba_downsampled' in obs:
        rgba = obs["rgba_downsampled"]
    else:
        rgba = obs["rgba"]
    seg_mask = obs["segmentation"]["data"]
    id_to_label_dict = obs["segmentation"]["info"]["idToLabels"]
    bgr_color = tuple(rgb_color[::-1])

    assert rgba.shape[2] == 4, "Expected RGBA image"
    rgb_img = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR)
    output = rgb_img.copy()

    # Build mapping: label string -> class_id
    label_to_id = build_single_label_map(id_to_label_dict)

    # Build class_id -> (color, label)
    color_map = {}
    for i, label in enumerate(target_labels):
        if label not in label_to_id:
            get_logger(__name__).warning(
                "Label '%s' not found in segmentation info, skipping.", label
            )
            continue
        class_id = label_to_id[label]
        color = colors[i] if colors and i < len(colors) else bgr_color
        color_map[class_id] = (color, label)

    for class_id, (color, label) in color_map.items():
        mask = (seg_mask == class_id).astype(np.uint8)
        if not np.any(mask):
            continue

        if "Mask" in anno_mode:
            mask_indices = np.where(mask == 1)
            for c in range(3):
                output[mask_indices[0], mask_indices[1], c] = (1 - alpha) * output[
                    mask_indices[0], mask_indices[1], c
                ] + alpha * color[c]

        if "Box" in anno_mode or "Mark" in anno_mode:
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

        if "Box" in anno_mode and contours:
            all_points = np.vstack(contours)
            x, y, w, h = cv2.boundingRect(all_points)
            x_min = max(0, x - BORDER_OFFSET)
            y_min = max(0, y - BORDER_OFFSET)
            x_max = min(output.shape[1], x + w + BORDER_OFFSET)
            y_max = min(output.shape[0], y + h + BORDER_OFFSET)
            cv2.rectangle(
                output, (x_min, y_min), (x_max, y_max), color, BOX_LINE_THICKNESS
            )

            if "Box_Mark" in anno_mode:
                raise NotImplementedError()

        if "Mark" in anno_mode and contours:
            cnt = max(contours, key=cv2.contourArea)
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.4  # smaller font
            thickness = 1
            padding = 3  # border padding

            (text_w, text_h), baseline = cv2.getTextSize(
                label, font, font_scale, thickness
            )

            # box top-left and bottom-right corners
            top_left = (cx - text_w // 2 - padding, cy - text_h // 2 - padding)
            bottom_right = (cx + text_w // 2 + padding, cy + text_h // 2 + padding)

            # draw black rectangle background
            cv2.rectangle(output, top_left, bottom_right, (0, 0, 0), thickness=-1)

            # text origin (bottom-left), y coordinate + text_h // 2 to align baseline
            text_org = (cx - text_w // 2, cy + text_h // 2 - baseline // 2 + 1)
            cv2.putText(
                output,
                label,
                text_org,
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

    alpha_channel = rgba[..., 3:]
    output_rgba = np.concatenate(
        [cv2.cvtColor(output, cv2.COLOR_BGR2RGB), alpha_channel], axis=-1
    )
    return output_rgba
