"""Configuration models and persistence for Signora."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
AUDIO_ASSETS_DIR = ASSETS_DIR / "audio"
DEFAULT_SIX_SEVEN_AUDIO_PATH = AUDIO_ASSETS_DIR / "six_seven.mp3"
DEFAULT_HUSS_AUDIO_PATH = AUDIO_ASSETS_DIR / "huss_huss_huss.mp3"
MODELS_DIR = ASSETS_DIR / "models"
DEFAULT_HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
DEFAULT_POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"
ASL_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_ASL_MODEL_PATH = ASL_MODELS_DIR / "asl_alphabet_model.joblib"
DEFAULT_ASL_DYNAMIC_MODEL_PATH = ASL_MODELS_DIR / "asl_dynamic_model.joblib"
DEFAULT_ASL_EXPERIMENTAL_MODEL_PATH = ASL_MODELS_DIR / "asl_experimental_user_model.joblib"
DEFAULT_ASL_EVAL_REPORT_PATH = ASL_MODELS_DIR / "evaluation_report.json"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CALIBRATION_PATH = DATA_DIR / "calibration_profile.json"
DEFAULT_ASL_PERSONALIZATION_PATH = DATA_DIR / "asl_personalization.json"
DEFAULT_ASL_COLLECTED_PATH = DATA_DIR / "user_collected_samples.json"
DEFAULT_SETTINGS_PATH = DATA_DIR / "user_settings.json"


class RecognitionMode(str, Enum):
    """Supported gesture recognition modes."""

    IDLE = "idle"
    FINGER_COUNT = "finger_count"
    SIX_SEVEN = "six_seven"
    HUSS = "huss"
    BOTH = "both"
    ASL = "asl"


@dataclass
class CameraConfig:
    """Webcam capture configuration."""

    device_index: int = 0
    width: int = 1280
    height: int = 720
    target_fps: int = 30
    mirror_horizontal: bool = True
    show_landmarks: bool = True


@dataclass
class DetectionConfig:
    """MediaPipe and finger-counting configuration."""

    model_path: str = str(DEFAULT_HAND_MODEL_PATH)
    max_num_hands: int = 2
    min_hand_detection_confidence: float = 0.6
    min_hand_presence_confidence: float = 0.6
    min_tracking_confidence: float = 0.55
    landmark_smoothing_min_cutoff: float = 1.4
    landmark_smoothing_beta: float = 0.05
    finger_stabilization_frames: int = 5
    min_hand_size_px_ratio: float = 0.08


@dataclass
class MotionConfig:
    """6-7 meme vertical oscillation detection thresholds."""

    window_seconds: float = 2.0
    min_normalized_amplitude: float = 0.42
    min_oscillation_cycles: int = 3  # Half-cycles (direction changes with sufficient swing)
    min_frequency_hz: float = 0.9
    max_frequency_hz: float = 5.5
    max_lateral_ratio: float = 1.35
    max_period_cv: float = 0.65
    cooldown_seconds: float = 2.2
    smoothing_alpha: float = 0.45
    two_hand_bonus_enabled: bool = True
    calibrated: bool = False


@dataclass
class SpeechConfig:
    """macOS offline speech output settings for finger counting (1-5)."""

    enabled: bool = True
    voice: str = "Samantha"
    rate_wpm: int = 195
    volume: float = 0.9
    cooldown_seconds: float = 1.5


@dataclass
class PoseConfig:
    """MediaPipe PoseLandmarker settings for upper-body forearm tracking."""

    model_path: str = str(DEFAULT_POSE_MODEL_PATH)
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    landmark_smoothing_min_cutoff: float = 1.8
    landmark_smoothing_beta: float = 0.08


@dataclass
class HussConfig:
    """HUSS HUSS HUSS chest cross-and-uncross temporal detection thresholds."""

    window_seconds: float = 3.2
    min_cycles: int = 2
    cross_threshold: float = 0.08  # Normalized wrist separation <= cross_threshold => crossed
    uncross_threshold: float = 0.38  # Normalized wrist separation >= uncross_threshold => uncrossed
    min_separation_swing: float = 0.42
    min_uncross_speed: float = 0.65  # Shoulder-widths per second
    max_half_cycle_seconds: float = 1.25
    max_cycle_gap_seconds: float = 1.6
    max_chest_y_offset: float = 1.05
    min_landmark_visibility: float = 0.4
    min_confidence: float = 0.6
    cooldown_seconds: float = 2.5


@dataclass
class MemeAudioConfig:
    """Local audio file playback settings for the 6-7 meme gesture."""

    enabled: bool = True
    file_path: str = str(DEFAULT_SIX_SEVEN_AUDIO_PATH)
    volume: float = 0.9
    cooldown_seconds: float = 2.0


@dataclass
class HussAudioConfig:
    """Local audio file playback settings for the HUSS HUSS HUSS gesture."""

    enabled: bool = True
    file_path: str = str(DEFAULT_HUSS_AUDIO_PATH)
    volume: float = 0.9
    cooldown_seconds: float = 2.5


@dataclass
class ASLConfig:
    """Signora ASL sign recognition, personalization, smoothing, and voice settings."""

    model_path: str = str(DEFAULT_ASL_MODEL_PATH)
    dynamic_model_path: str = str(DEFAULT_ASL_DYNAMIC_MODEL_PATH)
    personalization_path: str = str(DEFAULT_ASL_PERSONALIZATION_PATH)
    confidence_threshold: float = 0.70
    low_confidence_threshold: float = 0.42
    prediction_smoothing_frames: int = 5
    letter_insertion_delay_seconds: float = 0.85
    duplicate_suppression_seconds: float = 0.90
    hand_tracking_confidence: float = 0.60
    canonicalize_left_hand: bool = True
    personalization_enabled: bool = True
    personalization_blend_weight: float = 0.45
    multimodal_pose_enabled: bool = False
    multimodal_face_enabled: bool = False
    autocomplete_enabled: bool = True
    speech_enabled: bool = True
    auto_speak_confirmed: bool = False
    speech_voice: str = "Samantha"
    speech_rate_wpm: int = 185
    speech_volume: float = 0.90


@dataclass
class AppConfig:
    """Top-level configuration container."""

    mode: RecognitionMode = RecognitionMode.ASL
    auto_start_camera: bool = False
    theme: str = "Light"
    saved_words: list[str] = field(default_factory=list)
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    huss: HussConfig = field(default_factory=HussConfig)
    asl: ASLConfig = field(default_factory=ASLConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    meme_audio: MemeAudioConfig = field(default_factory=MemeAudioConfig)
    huss_audio: HussAudioConfig = field(default_factory=HussAudioConfig)
    max_history_items: int = 50

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        data = asdict(self)
        data["mode"] = self.mode.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        """Reconstruct AppConfig from a dictionary, ignoring unknown keys."""
        mode_raw = data.get("mode", RecognitionMode.ASL.value)
        try:
            mode = RecognitionMode(mode_raw)
        except ValueError:
            mode = RecognitionMode.ASL

        raw_saved = data.get("saved_words", [])
        saved_words = [str(w).strip().upper() for w in raw_saved if str(w).strip()] if isinstance(raw_saved, list) else []

        return cls(
            mode=mode,
            auto_start_camera=bool(data.get("auto_start_camera", False)),
            theme=str(data.get("theme", "Light")),
            saved_words=saved_words,
            camera=_build_dc(CameraConfig, data.get("camera", {})),
            detection=_build_dc(DetectionConfig, data.get("detection", {})),
            pose=_build_dc(PoseConfig, data.get("pose", {})),
            motion=_build_dc(MotionConfig, data.get("motion", {})),
            huss=_build_dc(HussConfig, data.get("huss", {})),
            asl=_build_dc(ASLConfig, data.get("asl", {})),
            speech=_build_dc(SpeechConfig, data.get("speech", {})),
            meme_audio=_build_dc(MemeAudioConfig, data.get("meme_audio", {})),
            huss_audio=_build_dc(HussAudioConfig, data.get("huss_audio", {})),
            max_history_items=int(data.get("max_history_items", 50)),
        )

    def save(self, path: Path = DEFAULT_SETTINGS_PATH) -> None:
        """Persist settings locally as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_SETTINGS_PATH) -> "AppConfig":
        """Load settings from JSON if present, else return defaults."""
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return cls.from_dict(raw)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
        return cls()


def _relocate_stale_path(val: Any) -> Any:
    """Remap stale absolute paths from a renamed/moved repo folder onto current PROJECT_ROOT."""
    if not isinstance(val, str) or not val:
        return val
    p = Path(val)
    if p.exists():
        return val
    for anchor in ("models/", "assets/", "data/"):
        idx = val.find(anchor)
        if idx >= 0:
            candidate = PROJECT_ROOT / val[idx:]
            if candidate.exists() or anchor == "data/" or anchor == "models/":
                return str(candidate)
    return val


def _build_dc(dc_cls: type[Any], values: dict[str, Any]) -> Any:
    """Construct a dataclass instance filtering out unrecognized keys."""
    if not isinstance(values, dict):
        return dc_cls()
    valid_fields = set(dc_cls.__dataclass_fields__.keys())
    filtered = {}
    for k, v in values.items():
        if k not in valid_fields:
            continue
        if k.endswith("_path") or k == "file_path":
            v = _relocate_stale_path(v)
        filtered[k] = v
    return dc_cls(**filtered)
