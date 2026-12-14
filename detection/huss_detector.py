"""Independent temporal detector for the HUSS HUSS HUSS chest cross-and-uncross gesture."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from app.config import HussConfig
from detection.models import (
    DetectedHand,
    DetectedPose,
    HussAnalysis,
    POSE_LEFT_ELBOW,
    POSE_LEFT_SHOULDER,
    POSE_LEFT_WRIST,
    POSE_RIGHT_ELBOW,
    POSE_RIGHT_SHOULDER,
    POSE_RIGHT_WRIST,
    WRIST,
)


def _segments_intersect(
    a1: np.ndarray,
    a2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
) -> bool:
    """Return True if 2D line segments a1-a2 and b1-b2 intersect."""
    def _ccw(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0]))

    d1 = _ccw(a1, b1, b2)
    d2 = _ccw(a2, b1, b2)
    d3 = _ccw(a1, a2, b1)
    d4 = _ccw(a1, a2, b2)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


@dataclass
class _CompletedCycle:
    t_cross: float
    t_uncross: float
    min_sep: float
    max_sep: float
    swing: float
    speed: float


@dataclass
class _PendingUncross:
    t_cross_peak: float
    min_sep: float
    t_enter_uncross: float
    max_sep: float
    t_max_sep: float
    committed: bool = False


class HussDetector:
    """Detects repeated rapid chest-level forearm cross-and-uncross cycles."""

    def __init__(self, config: HussConfig | None = None) -> None:
        self.config = config or HussConfig()
        self._state: str = "idle"  # "idle" | "crossed" | "uncrossed"
        self._cross_peak_t: float = 0.0
        self._min_cross_sep: float = 0.0
        self._pending: _PendingUncross | None = None
        self._cycles: deque[_CompletedCycle] = deque()
        self._left_trail: deque[tuple[float, float, float]] = deque()
        self._right_trail: deque[tuple[float, float, float]] = deque()
        self._last_trigger_t: float = -1e9

    def update_config(self, config: HussConfig) -> None:
        """Update detection thresholds cleanly."""
        self.config = config

    def reset(self) -> None:
        """Reset temporal state, trails, and cycle history."""
        self._state = "idle"
        self._cross_peak_t = 0.0
        self._min_cross_sep = 0.0
        self._pending = None
        self._cycles.clear()
        self._left_trail.clear()
        self._right_trail.clear()

    def reset_cooldown(self) -> None:
        """Reset cooldown timer."""
        self._last_trigger_t = -1e9

    def update(
        self,
        pose: DetectedPose | None,
        hands: Sequence[DetectedHand],
        timestamp_s: float,
    ) -> HussAnalysis:
        """Process one frame of pose (and optional hand) landmarks and evaluate HUSS cycles."""
        cfg = self.config
        self._prune_old(timestamp_s)

        if pose is None:
            self._state = "idle"
            self._pending = None
            return HussAnalysis(
                detected=False,
                confidence=0.0,
                cycles_completed=len(self._cycles),
                is_crossed=False,
                in_chest_zone=False,
                wrist_separation=0.0,
                forearms_intersecting=False,
                reason="Upper body not visible",
                left_wrist_trail=[(x, y) for _, x, y in self._left_trail],
                right_wrist_trail=[(x, y) for _, x, y in self._right_trail],
            )

        required_indices = (
            POSE_LEFT_SHOULDER,
            POSE_RIGHT_SHOULDER,
            POSE_LEFT_ELBOW,
            POSE_RIGHT_ELBOW,
            POSE_LEFT_WRIST,
            POSE_RIGHT_WRIST,
        )
        if any(pose.visibility[i] < cfg.min_landmark_visibility for i in required_indices):
            return HussAnalysis(
                detected=False,
                confidence=0.0,
                cycles_completed=len(self._cycles),
                is_crossed=False,
                in_chest_zone=False,
                wrist_separation=0.0,
                forearms_intersecting=False,
                reason="Arms or shoulders partially obscured",
                left_wrist_trail=[(x, y) for _, x, y in self._left_trail],
                right_wrist_trail=[(x, y) for _, x, y in self._right_trail],
            )

        sw = pose.shoulder_width
        if sw < 0.08:
            return HussAnalysis(
                detected=False,
                confidence=0.0,
                cycles_completed=len(self._cycles),
                is_crossed=False,
                in_chest_zone=False,
                wrist_separation=0.0,
                forearms_intersecting=False,
                reason="Face camera squarely for chest tracking",
                left_wrist_trail=[(x, y) for _, x, y in self._left_trail],
                right_wrist_trail=[(x, y) for _, x, y in self._right_trail],
            )

        pts = pose.landmarks[:, :2]
        l_sh = pts[POSE_LEFT_SHOULDER]
        r_sh = pts[POSE_RIGHT_SHOULDER]
        l_el = pts[POSE_LEFT_ELBOW]
        r_el = pts[POSE_RIGHT_ELBOW]
        l_wr = pts[POSE_LEFT_WRIST].copy()
        r_wr = pts[POSE_RIGHT_WRIST].copy()

        # Refine pose wrist coords when MediaPipe HandLandmarker sees matching hand wrists
        for hand in hands:
            hw = hand.landmarks[WRIST, :2]
            dl = float(np.linalg.norm(hw - l_wr))
            dr = float(np.linalg.norm(hw - r_wr))
            if dl < dr and dl < 0.40 * sw:
                l_wr = 0.65 * l_wr + 0.35 * hw
            elif dr < dl and dr < 0.40 * sw:
                r_wr = 0.65 * r_wr + 0.35 * hw

        self._left_trail.append((timestamp_s, float(l_wr[0]), float(l_wr[1])))
        self._right_trail.append((timestamp_s, float(r_wr[0]), float(r_wr[1])))

        chest_x, chest_y = pose.chest_center
        in_chest_y = (
            abs(float(l_wr[1]) - chest_y) <= cfg.max_chest_y_offset * sw
            and abs(float(r_wr[1]) - chest_y) <= cfg.max_chest_y_offset * sw
        )
        in_chest_x = (
            abs(float(l_wr[0]) - chest_x) <= 1.9 * sw
            and abs(float(r_wr[0]) - chest_x) <= 1.9 * sw
        )
        wrists_near_midline = (
            0.5 * (abs(float(l_wr[0]) - chest_x) + abs(float(r_wr[0]) - chest_x)) <= 0.85 * sw
        )
        in_chest_zone = bool(in_chest_y and in_chest_x)

        # Signed wrist separation relative to shoulder direction (mirror-invariant)
        dir_sign = 1.0 if float(l_sh[0] - r_sh[0]) >= 0.0 else -1.0
        wrist_sep = float(((l_wr[0] - r_wr[0]) * dir_sign) / sw)

        forearms_intersecting = _segments_intersect(l_el, l_wr, r_el, r_wr)

        is_crossed_now = bool(
            in_chest_zone
            and wrists_near_midline
            and (wrist_sep <= cfg.cross_threshold or forearms_intersecting)
        )
        is_uncrossed_now = bool(
            (not forearms_intersecting) and (wrist_sep >= cfg.uncross_threshold)
        )

        # State machine transitions
        if is_crossed_now:
            # Finalize any pending uncross before starting new cross
            if self._pending is not None and not self._pending.committed:
                self._try_commit_pending()
            self._pending = None

            if self._state != "crossed":
                self._state = "crossed"
                self._cross_peak_t = timestamp_s
                self._min_cross_sep = wrist_sep
            else:
                if wrist_sep <= self._min_cross_sep:
                    self._min_cross_sep = wrist_sep
                    self._cross_peak_t = timestamp_s

        elif is_uncrossed_now and in_chest_zone:
            if self._state == "crossed":
                self._state = "uncrossed"
                self._pending = _PendingUncross(
                    t_cross_peak=self._cross_peak_t,
                    min_sep=self._min_cross_sep,
                    t_enter_uncross=timestamp_s,
                    max_sep=wrist_sep,
                    t_max_sep=timestamp_s,
                )
                self._try_commit_pending()
            elif self._state == "uncrossed" and self._pending is not None and not self._pending.committed:
                if wrist_sep >= self._pending.max_sep:
                    self._pending.max_sep = wrist_sep
                    self._pending.t_max_sep = timestamp_s
                self._try_commit_pending()
                # Stop waiting after 0.28s in uncrossed state
                if self._pending is not None and (timestamp_s - self._pending.t_enter_uncross) > 0.28:
                    self._pending = None
        elif not in_chest_zone:
            self._state = "idle"
            self._pending = None

        # Evaluate accumulated cycles inside rolling window
        cycles_count = len(self._cycles)
        in_cooldown = (timestamp_s - self._last_trigger_t) < cfg.cooldown_seconds

        if cycles_count >= cfg.min_cycles:
            conf = self._compute_confidence(list(self._cycles))
            if conf >= cfg.min_confidence and not in_cooldown:
                self._last_trigger_t = timestamp_s
                self._cycles.clear()
                return HussAnalysis(
                    detected=True,
                    confidence=conf,
                    cycles_completed=cycles_count,
                    is_crossed=is_crossed_now,
                    in_chest_zone=in_chest_zone,
                    wrist_separation=wrist_sep,
                    forearms_intersecting=forearms_intersecting,
                    reason="HUSS HUSS HUSS cross-and-uncross sequence confirmed",
                    left_wrist_trail=[(x, y) for _, x, y in self._left_trail],
                    right_wrist_trail=[(x, y) for _, x, y in self._right_trail],
                )
            if in_cooldown:
                return HussAnalysis(
                    detected=False,
                    confidence=conf,
                    cycles_completed=cycles_count,
                    is_crossed=is_crossed_now,
                    in_chest_zone=in_chest_zone,
                    wrist_separation=wrist_sep,
                    forearms_intersecting=forearms_intersecting,
                    reason="Cooldown active",
                    left_wrist_trail=[(x, y) for _, x, y in self._left_trail],
                    right_wrist_trail=[(x, y) for _, x, y in self._right_trail],
                )

        partial_conf = 0.0
        if cycles_count > 0:
            partial_conf = min(0.58, 0.30 + 0.25 * (cycles_count / max(cfg.min_cycles, 1)))
        elif is_crossed_now:
            partial_conf = 0.25

        reason = (
            "Crossed at chest — uncross rapidly!"
            if is_crossed_now
            else (
                f"Completed {cycles_count}/{cfg.min_cycles} cross-uncross cycles"
                if cycles_count > 0
                else ("Ready in chest zone" if in_chest_zone else "Move both hands to chest")
            )
        )

        return HussAnalysis(
            detected=False,
            confidence=partial_conf,
            cycles_completed=cycles_count,
            is_crossed=is_crossed_now,
            in_chest_zone=in_chest_zone,
            wrist_separation=wrist_sep,
            forearms_intersecting=forearms_intersecting,
            reason=reason,
            left_wrist_trail=[(x, y) for _, x, y in self._left_trail],
            right_wrist_trail=[(x, y) for _, x, y in self._right_trail],
        )

    def _try_commit_pending(self) -> None:
        p = self._pending
        if p is None or p.committed:
            return
        cfg = self.config
        dt = p.t_max_sep - p.t_cross_peak
        swing = p.max_sep - p.min_sep
        speed = swing / max(dt, 1e-4)

        if (
            0.03 <= dt <= cfg.max_half_cycle_seconds
            and swing >= cfg.min_separation_swing
            and speed >= cfg.min_uncross_speed
        ):
            # Enforce cycle continuity: clear stale cycle if gap was too large
            if self._cycles and (p.t_cross_peak - self._cycles[-1].t_uncross) > cfg.max_cycle_gap_seconds:
                self._cycles.clear()
            self._cycles.append(
                _CompletedCycle(
                    t_cross=p.t_cross_peak,
                    t_uncross=p.t_max_sep,
                    min_sep=p.min_sep,
                    max_sep=p.max_sep,
                    swing=swing,
                    speed=speed,
                )
            )
            p.committed = True

    def _prune_old(self, now_s: float) -> None:
        cutoff = max(now_s - self.config.window_seconds, self._last_trigger_t + 0.15)
        while self._cycles and self._cycles[0].t_uncross < cutoff:
            self._cycles.popleft()

        trail_cutoff = now_s - 1.2
        while self._left_trail and self._left_trail[0][0] < trail_cutoff:
            self._left_trail.popleft()
        while self._right_trail and self._right_trail[0][0] < trail_cutoff:
            self._right_trail.popleft()

    def _compute_confidence(self, cycles: list[_CompletedCycle]) -> float:
        cfg = self.config
        swings = np.array([c.swing for c in cycles], dtype=np.float64)
        speeds = np.array([c.speed for c in cycles], dtype=np.float64)

        swing_score = min(float(np.mean(swings)) / (cfg.min_separation_swing * 1.6), 1.0)
        speed_score = min(float(np.mean(speeds)) / (cfg.min_uncross_speed * 2.2), 1.0)
        cycle_score = min(len(cycles) / float(cfg.min_cycles + 1), 1.0)
        swing_cv = float(np.std(swings) / max(np.mean(swings), 1e-6)) if len(swings) >= 2 else 0.0
        rhythm_score = max(0.0, 1.0 - swing_cv / 0.85)

        return float(
            np.clip(
                0.35 * swing_score + 0.30 * speed_score + 0.20 * cycle_score + 0.15 * rhythm_score,
                0.55,
                0.99,
            )
        )
