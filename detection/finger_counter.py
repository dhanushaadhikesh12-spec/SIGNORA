"""Geometric, orientation-invariant finger counting (1-5) for left & right hands."""

from __future__ import annotations

import math

import numpy as np

from detection.models import (
    DetectedHand,
    FingerCountResult,
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
)


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle ABC in degrees (0..180)."""
    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-7 or norm_bc < 1e-7:
        return 0.0
    cos_val = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


class FingerCounter:
    """Counts raised fingers (0-5) from 21 hand landmarks without relying on screen-up heuristics."""

    # (name, mcp, pip, dip, tip)
    _FOUR_FINGERS: tuple[tuple[str, int, int, int, int], ...] = (
        ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
        ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
        ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP),
        ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
    )

    def __init__(
        self,
        min_hand_confidence: float = 0.55,
        min_hand_size: float = 0.06,
    ) -> None:
        self.min_hand_confidence = float(min_hand_confidence)
        self.min_hand_size = float(min_hand_size)

    def count_fingers(self, hand: DetectedHand) -> FingerCountResult:
        """Analyze a DetectedHand and determine which of the 5 fingers are raised."""
        pts = hand.landmarks[:, :2]
        if pts.shape != (21, 2):
            return FingerCountResult(
                is_valid=False,
                count=0,
                confidence=0.0,
                reason="Invalid landmark shape",
                handedness=hand.handedness,
            )

        if hand.confidence < self.min_hand_confidence:
            return FingerCountResult(
                is_valid=False,
                count=0,
                confidence=hand.confidence,
                reason="Low hand detection confidence",
                handedness=hand.handedness,
            )

        # Reject hands mostly cropped outside frame boundaries
        out_of_bounds = np.sum(
            (pts[:, 0] < -0.05) | (pts[:, 0] > 1.05) | (pts[:, 1] < -0.05) | (pts[:, 1] > 1.05)
        )
        if out_of_bounds > 3:
            return FingerCountResult(
                is_valid=False,
                count=0,
                confidence=0.0,
                reason="Hand partially out of frame",
                handedness=hand.handedness,
            )

        wrist = pts[WRIST]
        palm_len = float(np.linalg.norm(pts[MIDDLE_MCP] - wrist))
        palm_width = float(np.linalg.norm(pts[INDEX_MCP] - pts[PINKY_MCP]))

        if palm_len < self.min_hand_size or palm_width < self.min_hand_size * 0.35:
            return FingerCountResult(
                is_valid=False,
                count=0,
                confidence=0.0,
                reason="Hand too small or occluded",
                handedness=hand.handedness,
            )

        # Guard against edge-on profile hands where fingers overlap visually
        if palm_width / max(palm_len, 1e-6) < 0.14:
            return FingerCountResult(
                is_valid=False,
                count=0,
                confidence=hand.confidence * 0.4,
                reason="Hand turned edge-on; landmarks ambiguous",
                handedness=hand.handedness,
            )

        states: dict[str, bool] = {}
        finger_scores: list[float] = []

        # 1. Thumb detection (abduction + joint straightness + distance from pinky MCP)
        thumb_raised, thumb_score = self._is_thumb_raised(pts, palm_width)
        states["thumb"] = thumb_raised
        finger_scores.append(thumb_score)

        # 2. Index, middle, ring, pinky detection (angle + radial wrist extension)
        for name, mcp_i, pip_i, dip_i, tip_i in self._FOUR_FINGERS:
            raised, score = self._is_finger_raised(
                wrist=wrist,
                mcp=pts[mcp_i],
                pip=pts[pip_i],
                dip=pts[dip_i],
                tip=pts[tip_i],
            )
            states[name] = raised
            finger_scores.append(score)

        count = sum(1 for raised in states.values() if raised)
        # Combine MediaPipe hand confidence with average geometric clarity
        clarity = float(np.mean(finger_scores))
        combined_confidence = float(np.clip(0.55 * hand.confidence + 0.45 * clarity, 0.0, 1.0))

        return FingerCountResult(
            is_valid=True,
            count=count,
            finger_states=states,
            confidence=combined_confidence,
            reason="OK",
            handedness=hand.handedness,
        )

    @staticmethod
    def _is_finger_raised(
        wrist: np.ndarray,
        mcp: np.ndarray,
        pip: np.ndarray,
        dip: np.ndarray,
        tip: np.ndarray,
    ) -> tuple[bool, float]:
        """Check whether a non-thumb finger is extended regardless of hand orientation."""
        d_wrist_tip = float(np.linalg.norm(tip - wrist))
        d_wrist_pip = float(np.linalg.norm(pip - wrist))
        d_wrist_dip = float(np.linalg.norm(dip - wrist))
        d_mcp_tip = float(np.linalg.norm(tip - mcp))
        d_mcp_pip = float(np.linalg.norm(pip - mcp))

        pip_angle = _angle_deg(mcp, pip, dip)
        dip_angle = _angle_deg(pip, dip, tip)
        overall_angle = _angle_deg(mcp, pip, tip)

        # Radial extension from wrist and knuckle
        radially_extended = (
            d_wrist_tip > d_wrist_pip * 1.12
            and d_wrist_dip > d_wrist_pip * 1.01
            and d_mcp_tip > d_mcp_pip * 1.32
        )
        # Straightness at PIP/DIP joints
        straight_enough = (pip_angle >= 135.0 and dip_angle >= 135.0) or overall_angle >= 148.0

        raised = bool(radially_extended and straight_enough)

        # Confidence clarity: distance from decision boundary
        if raised:
            angle_margin = min((min(pip_angle, dip_angle) - 135.0) / 40.0, 1.0)
            dist_margin = min((d_wrist_tip / max(d_wrist_pip, 1e-6) - 1.12) / 0.35, 1.0)
            clarity = 0.72 + 0.28 * max(0.0, 0.5 * angle_margin + 0.5 * dist_margin)
        else:
            # Either clearly curled or clearly bent
            curl_margin = min((135.0 - min(pip_angle, dip_angle)) / 50.0, 1.0)
            clarity = 0.72 + 0.28 * max(0.0, curl_margin)

        return raised, float(np.clip(clarity, 0.4, 1.0))

    @staticmethod
    def _is_thumb_raised(pts: np.ndarray, palm_width: float) -> tuple[bool, float]:
        """Distinguish an extended thumb from a tucked thumb across left/right hands."""
        wrist = pts[WRIST]
        cmc = pts[THUMB_CMC]
        mcp = pts[THUMB_MCP]
        ip = pts[THUMB_IP]
        tip = pts[THUMB_TIP]
        index_mcp = pts[INDEX_MCP]
        pinky_mcp = pts[PINKY_MCP]

        angle_mcp = _angle_deg(cmc, mcp, ip)
        angle_ip = _angle_deg(mcp, ip, tip)

        d_tip_index = float(np.linalg.norm(tip - index_mcp)) / max(palm_width, 1e-6)
        d_tip_pinky = float(np.linalg.norm(tip - pinky_mcp)) / max(palm_width, 1e-6)
        d_tip_wrist = float(np.linalg.norm(tip - wrist))
        d_mcp_wrist = float(np.linalg.norm(mcp - wrist))

        straight = angle_mcp >= 132.0 and angle_ip >= 138.0
        abducted = d_tip_index >= 0.52 and d_tip_pinky >= 1.06
        extended_from_wrist = d_tip_wrist > d_mcp_wrist * 1.06

        raised = bool(straight and abducted and extended_from_wrist)
        if raised:
            abduction_margin = min((d_tip_pinky - 1.06) / 0.55, 1.0)
            clarity = 0.72 + 0.28 * max(0.0, abduction_margin)
        else:
            tuck_margin = min((1.06 - d_tip_pinky) / 0.45, 1.0)
            clarity = 0.72 + 0.28 * max(0.0, tuck_margin)

        return raised, float(np.clip(clarity, 0.4, 1.0))
