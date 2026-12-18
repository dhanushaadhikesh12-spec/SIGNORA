"""Adaptive user-specific ASL calibration & few-shot prototype adaptation layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from app.config import DEFAULT_ASL_PERSONALIZATION_PATH
from asl.feature_processor import FEATURE_DIM


@dataclass
class UserSignPrototype:
    """Validated user-specific feature prototype for one ASL letter."""

    letter: str
    mean_feature: list[float]  # L2-normalized 96-dim vector
    sample_count: int
    consistency_score: float
    updated_at_iso: str


@dataclass
class CalibrationSessionOutcome:
    """Validation and storage outcome of recording user samples for a sign."""

    success: bool
    letter: str
    accepted_count: int
    rejected_count: int
    consistency_score: float
    message: str


class ASLPersonalizer:
    """Learns user-specific signing prototypes locally without modifying the base model."""

    def __init__(
        self,
        storage_path: Path | str = DEFAULT_ASL_PERSONALIZATION_PATH,
        min_samples_required: int = 3,
        min_consistency_cosine: float = 0.78,
        blend_weight: float = 0.45,
    ) -> None:
        self.storage_path = Path(storage_path)
        self.min_samples_required = max(2, int(min_samples_required))
        self.min_consistency_cosine = float(min_consistency_cosine)
        self.blend_weight = float(np.clip(blend_weight, 0.0, 0.9))
        self.prototypes: dict[str, UserSignPrototype] = {}
        self.load()

    @property
    def calibrated_letters(self) -> list[str]:
        return sorted(self.prototypes.keys())

    def load(self) -> None:
        """Load saved user prototypes from local JSON if available."""
        self.prototypes.clear()
        if not self.storage_path.exists():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            items = raw.get("prototypes", {})
            for ch, entry in items.items():
                if not isinstance(entry, dict):
                    continue
                vec = entry.get("mean_feature", [])
                if len(vec) != FEATURE_DIM:
                    continue
                self.prototypes[str(ch).upper()] = UserSignPrototype(
                    letter=str(ch).upper(),
                    mean_feature=[float(x) for x in vec],
                    sample_count=int(entry.get("sample_count", 0)),
                    consistency_score=float(entry.get("consistency_score", 0.0)),
                    updated_at_iso=str(entry.get("updated_at_iso", "")),
                )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            self.prototypes.clear()

    def save(self) -> None:
        """Persist validated user prototypes locally."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "description": "User-specific prototype vectors for adaptive ASL recognition",
            "prototypes": {k: asdict(v) for k, v in sorted(self.prototypes.items())},
        }
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def reset(self) -> None:
        """Clear all user-specific prototypes and remove local file."""
        self.prototypes.clear()
        if self.storage_path.exists():
            self.storage_path.unlink()

    def remove_letter(self, letter: str) -> bool:
        """Remove personalization for a single letter."""
        clean = letter.strip().upper()
        if clean in self.prototypes:
            del self.prototypes[clean]
            self.save()
            return True
        return False

    def calibrate_letter(
        self,
        letter: str,
        raw_samples: Iterable[np.ndarray],
    ) -> CalibrationSessionOutcome:
        """Validate recorded samples, reject outliers, and store a clean user prototype."""
        clean_letter = letter.strip().upper()
        if not clean_letter or len(clean_letter) != 1 or not clean_letter.isalpha():
            return CalibrationSessionOutcome(
                success=False,
                letter=clean_letter,
                accepted_count=0,
                rejected_count=0,
                consistency_score=0.0,
                message="Select a valid single ASL letter (A–Z) to calibrate.",
            )

        valid_vecs: list[np.ndarray] = []
        rejected = 0
        for s in raw_samples:
            arr = np.asarray(s, dtype=np.float64).reshape(-1)
            if arr.shape != (FEATURE_DIM,) or not np.all(np.isfinite(arr)):
                rejected += 1
                continue
            norm = float(np.linalg.norm(arr))
            if norm < 1e-4:
                rejected += 1
                continue
            valid_vecs.append(arr / norm)

        if len(valid_vecs) < self.min_samples_required:
            return CalibrationSessionOutcome(
                success=False,
                letter=clean_letter,
                accepted_count=len(valid_vecs),
                rejected_count=rejected,
                consistency_score=0.0,
                message=(
                    f"Need at least {self.min_samples_required} valid samples for '{clean_letter}' "
                    f"(got {len(valid_vecs)})."
                ),
            )

        mat = np.stack(valid_vecs, axis=0)
        med = np.median(mat, axis=0)
        med_norm = float(np.linalg.norm(med))
        if med_norm < 1e-6:
            return CalibrationSessionOutcome(
                success=False,
                letter=clean_letter,
                accepted_count=0,
                rejected_count=len(valid_vecs) + rejected,
                consistency_score=0.0,
                message="Recorded samples were degenerate; please repeat clearly.",
            )
        med_unit = med / med_norm

        # Outlier rejection: keep samples matching median signing pose
        sims = mat @ med_unit
        kept_mask = sims >= self.min_consistency_cosine
        kept = mat[kept_mask]
        rejected += int(np.sum(~kept_mask))

        if len(kept) < self.min_samples_required:
            mean_sim = float(np.mean(sims))
            return CalibrationSessionOutcome(
                success=False,
                letter=clean_letter,
                accepted_count=len(kept),
                rejected_count=rejected,
                consistency_score=mean_sim,
                message=(
                    f"Samples for '{clean_letter}' were too inconsistent (avg similarity {mean_sim:.2f}). "
                    "Hold the sign steady and repeat clearly."
                ),
            )

        proto = np.mean(kept, axis=0)
        proto_unit = proto / max(float(np.linalg.norm(proto)), 1e-8)
        consistency = float(np.mean(kept @ proto_unit))

        self.prototypes[clean_letter] = UserSignPrototype(
            letter=clean_letter,
            mean_feature=[float(x) for x in proto_unit],
            sample_count=int(len(kept)),
            consistency_score=round(consistency, 4),
            updated_at_iso=datetime.now(timezone.utc).isoformat(),
        )
        self.save()

        return CalibrationSessionOutcome(
            success=True,
            letter=clean_letter,
            accepted_count=int(len(kept)),
            rejected_count=rejected,
            consistency_score=consistency,
            message=(
                f"Calibrated '{clean_letter}' using {len(kept)} validated samples "
                f"(consistency {consistency * 100:.1f}%; {rejected} outlier(s) filtered)."
            ),
        )

    def adapt_probabilities(
        self,
        features: np.ndarray,
        classes: tuple[str, ...],
        base_probs: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Blend baseline class probabilities with user-specific prototype similarity scores."""
        if not self.prototypes or self.blend_weight <= 1e-4:
            return base_probs, False

        vec = np.asarray(features, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if vec.shape != (FEATURE_DIM,) or norm < 1e-4 or not np.all(np.isfinite(vec)):
            return base_probs, False
        unit = vec / norm

        # Compute cosine similarities against user-calibrated letters
        class_sims = np.full(len(classes), -1.0, dtype=np.float64)
        for idx, ch in enumerate(classes):
            proto = self.prototypes.get(ch)
            if proto is not None:
                p_vec = np.asarray(proto.mean_feature, dtype=np.float64)
                class_sims[idx] = float(np.dot(unit, p_vec))

        best_sim = float(np.max(class_sims))
        if best_sim < 0.78:
            # User pose does not strongly match any calibrated prototype -> preserve baseline
            return base_probs, False

        # Softmax over calibrated prototypes (uncalibrated classes receive small baseline prior)
        logits = np.where(class_sims >= 0.0, class_sims * 14.0, -5.0)
        logits -= float(np.max(logits))
        proto_probs = np.exp(logits)
        proto_probs /= float(np.sum(proto_probs))

        w = float(self.blend_weight)
        blended = (1.0 - w) * base_probs + w * proto_probs
        blended /= float(np.sum(blended))
        return blended, True
