"""Real-time wrist trajectory tracking and 6-7 vertical oscillation detector."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from app.config import MotionConfig
from detection.models import DetectedHand, MotionAnalysis, WRIST
from utils.smoothing import ExponentialMovingAverage


@dataclass
class _TrajectorySample:
    t: float
    x: float
    y: float
    hand_size: float


@dataclass
class _Extremum:
    t: float
    y_norm: float
    kind: str  # "min" (top peak) or "max" (bottom trough)


class _SingleHandBuffer:
    """Maintains smoothed wrist history for a single tracked hand slot."""

    def __init__(self, smoothing_alpha: float) -> None:
        self.samples: deque[_TrajectorySample] = deque()
        self.ema_x = ExponentialMovingAverage(alpha=smoothing_alpha)
        self.ema_y = ExponentialMovingAverage(alpha=smoothing_alpha)
        self.ema_size = ExponentialMovingAverage(alpha=0.25)
        self.last_seen_t: float = -1.0

    def reset(self) -> None:
        self.samples.clear()
        self.ema_x.reset()
        self.ema_y.reset()
        self.ema_size.reset()
        self.last_seen_t = -1.0

    def add(self, t: float, x: float, y: float, hand_size: float, window_s: float) -> None:
        sx = self.ema_x.update(x)
        sy = self.ema_y.update(y)
        ssize = self.ema_size.update(max(hand_size, 0.04))
        self.samples.append(_TrajectorySample(t=t, x=sx, y=sy, hand_size=ssize))
        self.last_seen_t = t

        cutoff = t - window_s
        while self.samples and self.samples[0].t < cutoff:
            self.samples.popleft()


class MotionTracker:
    """Tracks wrist coordinates over time to detect the 6-7 vertical bounce gesture."""

    def __init__(self, config: MotionConfig | None = None) -> None:
        self.config = config or MotionConfig()
        self._buffers: dict[int, _SingleHandBuffer] = {}
        self._last_trigger_t: float = -1e9
        self._gap_reset_s: float = 0.45

    def update_config(self, config: MotionConfig) -> None:
        """Apply updated motion thresholds without losing active cooldown state."""
        self.config = config
        for buf in self._buffers.values():
            buf.ema_x.alpha = config.smoothing_alpha
            buf.ema_y.alpha = config.smoothing_alpha

    def reset(self) -> None:
        """Clear all tracked wrist histories."""
        self._buffers.clear()

    def reset_cooldown(self) -> None:
        """Reset cooldown timer (useful for tests or mode changes)."""
        self._last_trigger_t = -1e9

    def update(self, hands: Sequence[DetectedHand], timestamp_s: float) -> MotionAnalysis:
        """Ingest current frame's detected hands and evaluate 6-7 motion criteria."""
        # Expire stale hand buffers if hand vanished for > _gap_reset_s
        present_slots = {h.hand_index for h in hands}
        for slot_idx in list(self._buffers.keys()):
            buf = self._buffers[slot_idx]
            if slot_idx not in present_slots and (timestamp_s - buf.last_seen_t) > self._gap_reset_s:
                del self._buffers[slot_idx]

        for hand in hands:
            slot = hand.hand_index
            buf = self._buffers.get(slot)
            if buf is None or (timestamp_s - buf.last_seen_t) > self._gap_reset_s:
                buf = _SingleHandBuffer(self.config.smoothing_alpha)
                self._buffers[slot] = buf
            wrist = hand.landmarks[WRIST]
            buf.add(
                t=timestamp_s,
                x=float(wrist[0]),
                y=float(wrist[1]),
                hand_size=hand.hand_size,
                window_s=self.config.window_seconds,
            )

        if not hands or not self._buffers:
            return MotionAnalysis(
                detected=False,
                confidence=0.0,
                amplitude=0.0,
                oscillation_cycles=0,
                frequency_hz=0.0,
                is_active_motion=False,
                reason="No hand tracked",
            )

        # Evaluate each active hand independently
        analyses: list[tuple[int, MotionAnalysis]] = []
        for hand in hands:
            buf = self._buffers.get(hand.hand_index)
            if buf is None:
                continue
            analysis = self._analyze_buffer(buf, timestamp_s)
            analyses.append((hand.hand_index, analysis))

        if not analyses:
            return MotionAnalysis(
                detected=False,
                confidence=0.0,
                amplitude=0.0,
                oscillation_cycles=0,
                frequency_hz=0.0,
                is_active_motion=False,
                reason="Insufficient history",
            )

        # Pick strongest single-hand analysis
        best_slot, best = max(analyses, key=lambda item: (item[1].detected, item[1].confidence, item[1].amplitude))

        # Mode C: Optional two-hand alternating / synchronized enhancement
        two_hand_synced = False
        if (
            self.config.two_hand_bonus_enabled
            and len(analyses) >= 2
            and self._check_two_hand_sync(analyses[0][0], analyses[1][0], timestamp_s)
        ):
            two_hand_synced = True
            boosted_conf = min(1.0, best.confidence + 0.14)
            # If both hands are actively oscillating together, allow slightly gentler single-hand threshold
            both_active = analyses[0][1].is_active_motion and analyses[1][1].is_active_motion
            detected_with_two = best.detected or (
                both_active
                and best.amplitude >= self.config.min_normalized_amplitude * 0.82
                and best.oscillation_cycles >= max(2, self.config.min_oscillation_cycles - 1)
                and self.config.min_frequency_hz <= best.frequency_hz <= self.config.max_frequency_hz
            )
            best = MotionAnalysis(
                detected=detected_with_two,
                confidence=boosted_conf if detected_with_two else best.confidence,
                amplitude=best.amplitude,
                oscillation_cycles=best.oscillation_cycles,
                frequency_hz=best.frequency_hz,
                is_active_motion=best.is_active_motion,
                two_hand_synced=True,
                direction=best.direction,
                wrist_trail=best.wrist_trail,
                reason="Two-hand 6-7 rhythm detected" if detected_with_two else best.reason,
            )

        # Cooldown check & fresh-gesture enforcement
        in_cooldown = (timestamp_s - self._last_trigger_t) < self.config.cooldown_seconds
        if best.detected:
            if in_cooldown:
                best = MotionAnalysis(
                    detected=False,
                    confidence=best.confidence,
                    amplitude=best.amplitude,
                    oscillation_cycles=best.oscillation_cycles,
                    frequency_hz=best.frequency_hz,
                    is_active_motion=True,
                    two_hand_synced=two_hand_synced,
                    direction=best.direction,
                    wrist_trail=best.wrist_trail,
                    reason="Cooldown active",
                )
            else:
                self._last_trigger_t = timestamp_s

        return best

    def _analyze_buffer(self, buf: _SingleHandBuffer, timestamp_s: float) -> MotionAnalysis:
        """Analyze one hand's trajectory buffer for consistent vertical oscillation."""
        # Only analyze samples collected after the last trigger + brief settle margin
        # so one continuous gesture cannot re-trigger immediately on leftover buffer samples.
        eligible_after = self._last_trigger_t + 0.25
        samples = [s for s in buf.samples if s.t >= eligible_after]
        trail = [(s.x, s.y) for s in list(buf.samples)[-35:]]

        if len(samples) < 8:
            return MotionAnalysis(
                detected=False,
                confidence=0.0,
                amplitude=0.0,
                oscillation_cycles=0,
                frequency_hz=0.0,
                is_active_motion=False,
                wrist_trail=trail,
                reason="Collecting trajectory samples",
            )

        ts = np.array([s.t for s in samples], dtype=np.float64)
        xs = np.array([s.x for s in samples], dtype=np.float64)
        ys = np.array([s.y for s in samples], dtype=np.float64)
        scales = np.array([s.hand_size for s in samples], dtype=np.float64)

        scale = float(np.median(scales))
        scale = max(scale, 0.04)

        y_norm = (ys - ys.mean()) / scale
        x_norm = (xs - xs.mean()) / scale

        # Recent instantaneous vertical direction
        recent_dy = float(ys[-1] - ys[-min(4, len(ys))]) / scale
        if recent_dy < -0.04:
            direction = -1  # Moving up
        elif recent_dy > 0.04:
            direction = 1  # Moving down
        else:
            direction = 0

        # Extract alternating extrema with hysteresis
        hysteresis = max(0.14, self.config.min_normalized_amplitude * 0.58)
        extrema = self._extract_extrema(ts, y_norm, hysteresis)

        if len(extrema) < 2:
            # Check raw vertical range for active motion indicator
            raw_amp = float(y_norm.max() - y_norm.min())
            return MotionAnalysis(
                detected=False,
                confidence=min(0.3, raw_amp / max(self.config.min_normalized_amplitude, 1e-6) * 0.25),
                amplitude=raw_amp,
                oscillation_cycles=0,
                frequency_hz=0.0,
                is_active_motion=raw_amp >= self.config.min_normalized_amplitude * 0.55,
                direction=direction,
                wrist_trail=trail,
                reason="Insufficient vertical reversals",
            )

        # Compute consecutive valid half-cycles (up->down or down->up swings)
        half_cycles: list[tuple[float, float, float, float]] = []  # (t_start, t_end, swing, dt)
        for i in range(1, len(extrema)):
            prev_e = extrema[i - 1]
            curr_e = extrema[i]
            swing = abs(curr_e.y_norm - prev_e.y_norm)
            dt = curr_e.t - prev_e.t
            if swing >= self.config.min_normalized_amplitude * 0.72 and 0.06 <= dt <= 0.95:
                half_cycles.append((prev_e.t, curr_e.t, swing, dt))
            else:
                # Break streak if an old gap occurred; keep latest contiguous burst
                if (timestamp_s - curr_e.t) < 1.0 and half_cycles:
                    half_cycles = []

        # Keep only the most recent contiguous burst (gaps <= 0.65s between swings)
        contiguous: list[tuple[float, float, float, float]] = []
        for hc in half_cycles:
            if contiguous and (hc[0] - contiguous[-1][1]) > 0.65:
                contiguous = [hc]
            else:
                contiguous.append(hc)

        if not contiguous:
            return MotionAnalysis(
                detected=False,
                confidence=0.1,
                amplitude=float(y_norm.max() - y_norm.min()),
                oscillation_cycles=0,
                frequency_hz=0.0,
                is_active_motion=False,
                direction=direction,
                wrist_trail=trail,
                reason="No consistent oscillation burst",
            )

        # Reject stale bursts that finished too long ago (> 0.6s before current frame)
        burst_end_t = contiguous[-1][1]
        if (timestamp_s - burst_end_t) > 0.65:
            return MotionAnalysis(
                detected=False,
                confidence=0.0,
                amplitude=0.0,
                oscillation_cycles=0,
                frequency_hz=0.0,
                is_active_motion=False,
                direction=direction,
                wrist_trail=trail,
                reason="Motion burst ended",
            )

        swings = np.array([c[2] for c in contiguous], dtype=np.float64)
        dts = np.array([c[3] for c in contiguous], dtype=np.float64)
        mean_amp = float(np.mean(swings))
        mean_dt = float(np.mean(dts))
        freq_hz = 1.0 / (2.0 * max(mean_dt, 1e-4))
        cycles_count = len(contiguous)

        # Compute vertical vs lateral displacement over the burst window
        burst_start_t = contiguous[0][0]
        mask = (ts >= burst_start_t) & (ts <= timestamp_s)
        bx = x_norm[mask]
        by = y_norm[mask]
        dy_path = float(np.sum(np.abs(np.diff(by)))) if len(by) >= 2 else 0.0
        dx_path = float(np.sum(np.abs(np.diff(bx)))) if len(bx) >= 2 else 0.0
        lateral_ratio = dx_path / max(dy_path, 1e-6)

        period_cv = float(np.std(dts) / max(mean_dt, 1e-6)) if len(dts) >= 2 else 0.0
        amp_cv = float(np.std(swings) / max(mean_amp, 1e-6)) if len(swings) >= 2 else 0.0

        is_active = cycles_count >= 1 and mean_amp >= self.config.min_normalized_amplitude * 0.65

        # Validate all rejection criteria
        if cycles_count < self.config.min_oscillation_cycles:
            conf = min(0.55, 0.25 * cycles_count)
            return MotionAnalysis(
                detected=False,
                confidence=conf,
                amplitude=mean_amp,
                oscillation_cycles=cycles_count,
                frequency_hz=freq_hz,
                is_active_motion=is_active,
                direction=direction,
                wrist_trail=trail,
                reason=f"Need {self.config.min_oscillation_cycles} swings (got {cycles_count})",
            )

        if mean_amp < self.config.min_normalized_amplitude:
            return MotionAnalysis(
                detected=False,
                confidence=0.35,
                amplitude=mean_amp,
                oscillation_cycles=cycles_count,
                frequency_hz=freq_hz,
                is_active_motion=is_active,
                direction=direction,
                wrist_trail=trail,
                reason="Amplitude below threshold",
            )

        if not (self.config.min_frequency_hz <= freq_hz <= self.config.max_frequency_hz):
            return MotionAnalysis(
                detected=False,
                confidence=0.3,
                amplitude=mean_amp,
                oscillation_cycles=cycles_count,
                frequency_hz=freq_hz,
                is_active_motion=is_active,
                direction=direction,
                wrist_trail=trail,
                reason=f"Frequency {freq_hz:.2f} Hz out of range",
            )

        if lateral_ratio > self.config.max_lateral_ratio:
            return MotionAnalysis(
                detected=False,
                confidence=0.2,
                amplitude=mean_amp,
                oscillation_cycles=cycles_count,
                frequency_hz=freq_hz,
                is_active_motion=False,
                direction=direction,
                wrist_trail=trail,
                reason="Movement is mostly lateral, not up-and-down",
            )

        if period_cv > self.config.max_period_cv or amp_cv > 0.72:
            return MotionAnalysis(
                detected=False,
                confidence=0.35,
                amplitude=mean_amp,
                oscillation_cycles=cycles_count,
                frequency_hz=freq_hz,
                is_active_motion=is_active,
                direction=direction,
                wrist_trail=trail,
                reason="Movement rhythm inconsistent",
            )

        # Compute confidence score from amplitude, cycle count, vertical purity, and rhythm steadiness
        amp_score = min(mean_amp / (self.config.min_normalized_amplitude * 1.45), 1.0)
        cycle_score = min(cycles_count / (self.config.min_oscillation_cycles + 1.0), 1.0)
        vertical_score = max(0.0, 1.0 - lateral_ratio / max(self.config.max_lateral_ratio, 1e-6))
        rhythm_score = max(0.0, 1.0 - period_cv / max(self.config.max_period_cv, 1e-6))
        confidence = float(
            np.clip(
                0.35 * amp_score + 0.30 * cycle_score + 0.20 * vertical_score + 0.15 * rhythm_score,
                0.62,
                0.99,
            )
        )

        return MotionAnalysis(
            detected=True,
            confidence=confidence,
            amplitude=mean_amp,
            oscillation_cycles=cycles_count,
            frequency_hz=freq_hz,
            is_active_motion=True,
            direction=direction,
            wrist_trail=trail,
            reason="6-7 vertical oscillation confirmed",
        )

    @staticmethod
    def _extract_extrema(ts: np.ndarray, y_norm: np.ndarray, hysteresis: float) -> list[_Extremum]:
        """Extract alternating local peaks and troughs ignoring jitter below hysteresis."""
        extrema: list[_Extremum] = []
        if len(y_norm) < 3:
            return extrema

        min_val = float(y_norm[0])
        min_t = float(ts[0])
        max_val = float(y_norm[0])
        max_t = float(ts[0])
        trend = 0  # 0 unknown, 1 going down (increasing y), -1 going up (decreasing y)

        for t, val in zip(ts[1:], y_norm[1:]):
            t_f = float(t)
            v_f = float(val)

            if trend == 0:
                if v_f < min_val:
                    min_val, min_t = v_f, t_f
                if v_f > max_val:
                    max_val, max_t = v_f, t_f
                if (v_f - min_val) >= hysteresis:
                    extrema.append(_Extremum(t=min_t, y_norm=min_val, kind="min"))
                    trend = 1
                    max_val, max_t = v_f, t_f
                elif (max_val - v_f) >= hysteresis:
                    extrema.append(_Extremum(t=max_t, y_norm=max_val, kind="max"))
                    trend = -1
                    min_val, min_t = v_f, t_f
            elif trend == 1:  # Currently moving down (searching for bottom trough / max y)
                if v_f >= max_val:
                    max_val, max_t = v_f, t_f
                elif (max_val - v_f) >= hysteresis:
                    extrema.append(_Extremum(t=max_t, y_norm=max_val, kind="max"))
                    trend = -1
                    min_val, min_t = v_f, t_f
            else:  # trend == -1: Moving up (searching for top peak / min y)
                if v_f <= min_val:
                    min_val, min_t = v_f, t_f
                elif (v_f - min_val) >= hysteresis:
                    extrema.append(_Extremum(t=min_t, y_norm=min_val, kind="min"))
                    trend = 1
                    max_val, max_t = v_f, t_f

        # Append trailing extremum if significant excursion occurred since last locked extremum
        if extrema:
            last = extrema[-1]
            if trend == 1 and abs(max_val - last.y_norm) >= hysteresis * 0.85:
                extrema.append(_Extremum(t=max_t, y_norm=max_val, kind="max"))
            elif trend == -1 and abs(last.y_norm - min_val) >= hysteresis * 0.85:
                extrema.append(_Extremum(t=min_t, y_norm=min_val, kind="min"))

        return extrema

    def _check_two_hand_sync(self, slot_a: int, slot_b: int, timestamp_s: float) -> bool:
        """Check if two hands move together (synchronized or alternating 6-7 juggle)."""
        buf_a = self._buffers.get(slot_a)
        buf_b = self._buffers.get(slot_b)
        if buf_a is None or buf_b is None:
            return False

        cutoff = max(timestamp_s - 1.2, self._last_trigger_t + 0.2)
        sa = [s for s in buf_a.samples if s.t >= cutoff]
        sb = [s for s in buf_b.samples if s.t >= cutoff]
        if len(sa) < 8 or len(sb) < 8:
            return False

        # Align on common time grid
        t_start = max(sa[0].t, sb[0].t)
        t_end = min(sa[-1].t, sb[-1].t)
        if t_end - t_start < 0.45:
            return False

        grid = np.linspace(t_start, t_end, 20)
        ya = np.interp(grid, [s.t for s in sa], [s.y for s in sa])
        yb = np.interp(grid, [s.t for s in sb], [s.y for s in sb])

        va = np.diff(ya)
        vb = np.diff(yb)
        std_a = float(np.std(va))
        std_b = float(np.std(vb))
        if std_a < 1e-4 or std_b < 1e-4:
            return False

        corr = float(np.corrcoef(va, vb)[0, 1])
        if math.isnan(corr):
            return False
        # Strong positive (synchronized bounce) or negative (alternating see-saw 6-7!) correlation
        return abs(corr) >= 0.42
