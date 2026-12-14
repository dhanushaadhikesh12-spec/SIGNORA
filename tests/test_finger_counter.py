"""Unit tests for geometric finger counting and invalid hand rejection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from detection.finger_counter import FingerCounter
from detection.models import DetectedHand


def _make_hand(
    thumb: bool = False,
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    handedness: str = "Right",
    confidence: float = 0.95,
    rotation_deg: float = 0.0,
    mirror_x: bool = False,
    scale: float = 1.0,
) -> DetectedHand:
    """Construct a realistic 21-landmark hand pose in normalized [0..1] coordinates."""
    pts = np.zeros((21, 3), dtype=np.float64)

    # Palm anchor points centered around (0.5, 0.7)
    pts[0] = [0.0, 0.22, 0.0]  # WRIST
    pts[1] = [-0.06, 0.16, 0.0]  # THUMB_CMC
    pts[5] = [-0.09, 0.0, 0.0]  # INDEX_MCP
    pts[9] = [-0.03, -0.02, 0.0]  # MIDDLE_MCP
    pts[13] = [0.03, -0.01, 0.0]  # RING_MCP
    pts[17] = [0.09, 0.02, 0.0]  # PINKY_MCP

    # Thumb
    if thumb:
        pts[2] = [-0.14, 0.10, 0.0]
        pts[3] = [-0.20, 0.03, 0.0]
        pts[4] = [-0.26, -0.04, 0.0]
    else:
        # Tucked across palm toward ring MCP
        pts[2] = [-0.08, 0.09, 0.0]
        pts[3] = [-0.02, 0.04, 0.0]
        pts[4] = [0.04, 0.03, 0.0]

    # Four fingers: (mcp_idx, pip_idx, dip_idx, tip_idx, raised)
    finger_specs = [
        (5, 6, 7, 8, index, -0.01),
        (9, 10, 11, 12, middle, 0.0),
        (13, 14, 15, 16, ring, 0.01),
        (17, 18, 19, 20, pinky, 0.02),
    ]
    for mcp_i, pip_i, dip_i, tip_i, is_up, x_spread in finger_specs:
        mx, my, _ = pts[mcp_i]
        if is_up:
            pts[pip_i] = [mx + x_spread * 0.5, my - 0.08, 0.0]
            pts[dip_i] = [mx + x_spread * 0.8, my - 0.14, 0.0]
            pts[tip_i] = [mx + x_spread * 1.1, my - 0.20, 0.0]
        else:
            # Curled back down into the palm
            pts[pip_i] = [mx, my - 0.04, 0.0]
            pts[dip_i] = [mx, my + 0.03, 0.0]
            pts[tip_i] = [mx, my + 0.08, 0.0]

    if mirror_x:
        pts[:, 0] = -pts[:, 0]

    # Apply rotation around origin
    if rotation_deg != 0.0:
        rad = math.radians(rotation_deg)
        rot = np.array(
            [[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]],
            dtype=np.float64,
        )
        pts[:, :2] = pts[:, :2] @ rot.T

    pts[:, :2] = pts[:, :2] * scale + np.array([0.5, 0.6])
    hand_size = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
    bbox = (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )
    palm_center = (float(pts[[0, 5, 9, 13, 17], 0].mean()), float(pts[[0, 5, 9, 13, 17], 1].mean()))

    return DetectedHand(
        hand_index=0,
        handedness=handedness,  # type: ignore[arg-type]
        confidence=confidence,
        landmarks=pts,
        bbox=bbox,
        hand_size=hand_size,
        palm_center=palm_center,
    )


def test_zero_to_five_fingers() -> None:
    counter = FingerCounter()

    # 0 fingers (fist)
    res0 = counter.count_fingers(_make_hand())
    assert res0.is_valid
    assert res0.count == 0
    assert not any(res0.finger_states.values())

    # 1 finger (index)
    res1 = counter.count_fingers(_make_hand(index=True))
    assert res1.is_valid
    assert res1.count == 1
    assert res1.finger_states["index"] is True
    assert res1.finger_states["thumb"] is False

    # 1 finger (thumb only)
    res1_thumb = counter.count_fingers(_make_hand(thumb=True))
    assert res1_thumb.is_valid
    assert res1_thumb.count == 1
    assert res1_thumb.finger_states["thumb"] is True

    # 2 fingers (peace sign)
    res2 = counter.count_fingers(_make_hand(index=True, middle=True))
    assert res2.is_valid
    assert res2.count == 2

    # 3 fingers
    res3 = counter.count_fingers(_make_hand(index=True, middle=True, ring=True))
    assert res3.is_valid
    assert res3.count == 3

    # 4 fingers (thumb tucked)
    res4 = counter.count_fingers(_make_hand(index=True, middle=True, ring=True, pinky=True))
    assert res4.is_valid
    assert res4.count == 4
    assert res4.finger_states["thumb"] is False

    # 5 fingers (open hand)
    res5 = counter.count_fingers(
        _make_hand(thumb=True, index=True, middle=True, ring=True, pinky=True)
    )
    assert res5.is_valid
    assert res5.count == 5
    assert all(res5.finger_states.values())


@pytest.mark.parametrize("angle", [-45.0, 45.0, 90.0, 180.0])
def test_orientation_and_left_hand_invariance(angle: float) -> None:
    counter = FingerCounter()
    hand = _make_hand(
        thumb=True,
        index=True,
        middle=True,
        handedness="Left",
        rotation_deg=angle,
        mirror_x=True,
    )
    res = counter.count_fingers(hand)
    assert res.is_valid
    assert res.count == 3
    assert res.finger_states["thumb"] is True
    assert res.finger_states["index"] is True
    assert res.finger_states["middle"] is True


def test_rejects_low_confidence_or_obscured_hands() -> None:
    counter = FingerCounter(min_hand_confidence=0.6, min_hand_size=0.07)

    low_conf = _make_hand(index=True, confidence=0.35)
    assert counter.count_fingers(low_conf).is_valid is False

    tiny_hand = _make_hand(index=True, scale=0.1)
    assert counter.count_fingers(tiny_hand).is_valid is False

    # Partially off-screen hand
    cropped = _make_hand(thumb=True, index=True, middle=True, ring=True, pinky=True)
    cropped.landmarks[:8, 0] = -0.25
    assert counter.count_fingers(cropped).is_valid is False

    # Edge-on hand (compressed palm width)
    edge_on = _make_hand(index=True, middle=True)
    edge_on.landmarks[:, 0] = 0.5 + (edge_on.landmarks[:, 0] - 0.5) * 0.05
    assert counter.count_fingers(edge_on).is_valid is False
