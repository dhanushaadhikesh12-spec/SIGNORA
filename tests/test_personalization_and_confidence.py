"""Automated tests for SIGNBRIDGE adaptive personalization, confidence awareness, continuous tracking, dynamic vocabulary, and data collection."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from asl.confidence import ConfidenceEvaluator, calibrate_probabilities, normalized_entropy
from asl.continuous_tracker import ContinuousSignSegment, ContinuousSignTracker
from asl.data_collector import ASLDataCollector
from asl.dynamic_vocabulary import DYNAMIC_VOCABULARY_WORDS, DynamicVocabularyClassifier
from asl.feature_processor import FEATURE_DIM
from asl.models import ASLPrediction, ConfidenceTier
from asl.personalization import ASLPersonalizer
from asl.temporal_classifier import TemporalFrameSample
from detection.models import DetectedHand
from training.export_model import export_to_numpy_weights


def _unit_vec(seed: int, dim: int = FEATURE_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-6)


def _dummy_hand(wrist_xy: tuple[float, float] = (0.5, 0.5)) -> DetectedHand:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0, 0] = wrist_xy[0]
    pts[0, 1] = wrist_xy[1]
    pts[9, 0] = wrist_xy[0]
    pts[9, 1] = wrist_xy[1] - 0.12
    return DetectedHand(
        hand_index=0,
        landmarks=pts,
        handedness="Right",
        confidence=0.95,
        bbox=(0.3, 0.3, 0.7, 0.7),
        palm_center=(wrist_xy[0], wrist_xy[1] - 0.06),
        hand_size=0.12,
    )


def test_confidence_evaluator_tiers_and_oov() -> None:
    evaluator = ConfidenceEvaluator(
        high_threshold=0.72,
        low_threshold=0.45,
        max_entropy=0.70,
    )

    high_pred = ASLPrediction(
        letter="A",
        confidence=0.91,
        source="static_mlp",
        top_k=[("A", 0.91), ("S", 0.06), ("E", 0.03)],
        entropy_norm=0.18,
    )
    high_res = evaluator.assess(high_pred)
    assert high_res.tier == ConfidenceTier.HIGH_CONFIDENCE
    assert high_res.accepted_letter == "A"
    assert len(high_res.alternatives) >= 2

    low_pred = ASLPrediction(
        letter="M",
        confidence=0.58,
        source="static_mlp",
        top_k=[("M", 0.58), ("N", 0.34), ("S", 0.08)],
        entropy_norm=0.52,
    )
    low_res = evaluator.assess(low_pred)
    assert low_res.tier == ConfidenceTier.LOW_CONFIDENCE
    assert low_res.accepted_letter == ""
    assert low_res.candidate_letter == "M"
    assert "repeat" in low_res.guidance.lower()

    oov_pred = ASLPrediction(
        letter="C",
        confidence=0.88,
        source="static_mlp",
        top_k=[("C", 0.88), ("O", 0.12)],
        oov_distance=22.0,
        is_out_of_vocabulary=True,
    )
    oov_res = evaluator.assess(oov_pred)
    assert oov_res.tier == ConfidenceTier.UNKNOWN_SIGN
    assert oov_res.accepted_letter == ""

    probs = np.array([0.85, 0.10, 0.05], dtype=np.float32)
    scaled = calibrate_probabilities(probs, temperature=1.2)
    assert abs(float(np.sum(scaled)) - 1.0) < 1e-5
    assert scaled[0] < probs[0]
    assert 0.0 <= normalized_entropy(scaled) <= 1.0


def test_personalization_validation_blending_persistence_and_reset(tmp_path: Path) -> None:
    store = tmp_path / "asl_personalization.json"
    pers = ASLPersonalizer(
        storage_path=store,
        min_samples_required=3,
        min_consistency_cosine=0.75,
        blend_weight=0.50,
    )

    base_a = _unit_vec(101)
    rng = np.random.default_rng(7)
    consistent_samples = [
        base_a + rng.normal(0.0, 0.04, size=FEATURE_DIM).astype(np.float32)
        for _ in range(5)
    ]
    outcome = pers.calibrate_letter("A", consistent_samples)
    assert outcome.success is True
    assert outcome.accepted_count >= 4
    assert "A" in pers.calibrated_letters

    # Inconsistent / corrupt samples must be rejected cleanly
    noisy_samples = [_unit_vec(seed) for seed in range(200, 205)]
    bad_outcome = pers.calibrate_letter("B", noisy_samples)
    assert bad_outcome.success is False
    assert "B" not in pers.calibrated_letters

    # Persistence reload check
    reloaded = ASLPersonalizer(storage_path=store, blend_weight=0.50)
    assert "A" in reloaded.calibrated_letters

    # Prototype adaptation shifts probability toward calibrated sign A
    classes = ["A", "E", "S"]
    base_probs = np.array([0.32, 0.36, 0.32], dtype=np.float64)
    adapted, used = reloaded.adapt_probabilities(base_a, classes, base_probs)
    assert used is True
    assert adapted[0] > adapted[1]

    # Reset removes personalization cleanly without deleting other code
    assert reloaded.remove_letter("A") is True
    assert reloaded.calibrated_letters == []
    reloaded.calibrate_letter("A", consistent_samples)
    reloaded.reset()
    assert reloaded.calibrated_letters == []


def test_continuous_tracker_segmentation_and_dynamic_vocabulary_status(tmp_path: Path) -> None:
    tracker = ContinuousSignTracker(
        transition_speed_threshold=1.50,
        min_sign_frames=3,
        end_pause_seconds=0.25,
    )
    assert tracker.update([], None, 0.0, None).state == "IDLE"
    hand = _dummy_hand((0.5, 0.5))
    for i in range(4):
        upd = tracker.update([hand], _unit_vec(10 + i), 0.1 + i * 0.05)
    assert upd.state == "SIGNING"

    # Sudden rapid wrist jump marks transition and emits completed segment
    hand_jump = _dummy_hand((0.5, 0.15))
    upd_t = tracker.update([hand_jump], _unit_vec(99), 0.32)
    assert upd_t.state == "TRANSITION"
    assert upd_t.sign_ended is True
    assert upd_t.completed_segment is not None
    assert len(upd_t.completed_segment.samples) >= 3

    # Missing dynamic model reports experimental / unavailable honestly (never fakes HELLO)
    missing_path = tmp_path / "missing_dynamic.joblib"
    dyn = DynamicVocabularyClassifier(missing_path)
    info = dyn.load(missing_path)
    assert info.is_loaded is False
    assert "Experimental" in info.status_text or "Unavailable" in info.status_text
    seg = ContinuousSignSegment(
        start_t=0.0,
        end_t=0.5,
        samples=[
            TemporalFrameSample(
                timestamp_s=0.1 * i,
                hand_features=_unit_vec(i),
                wrist_xy=(0.5, 0.5),
                index_tip_xy=(0.5, 0.35),
                pinky_tip_xy=(0.6, 0.4),
                hand_size=0.12,
            )
            for i in range(5)
        ],
    )
    assert dyn.predict_segment(seg) is None
    assert "HELLO" in DYNAMIC_VOCABULARY_WORDS


def test_data_collector_crud_export_and_isolated_experimental_training(tmp_path: Path) -> None:
    storage = tmp_path / "collected.json"
    collector = ASLDataCollector(storage_path=storage)

    feat_a = _unit_vec(301)
    feat_b = _unit_vec(302)
    collector.add_static_sample("A", feat_a, quality_score=0.95)
    collector.add_static_sample("A", feat_a + 0.01, quality_score=0.90)
    collector.add_static_sample("B", feat_b, quality_score=0.92)
    collector.add_static_sample("B", feat_b + 0.01, quality_score=0.89)
    assert len(collector.samples) == 4
    assert collector.label_counts("static") == {"A": 2, "B": 2}

    # Sequence sample CRUD
    seq = np.zeros((8, FEATURE_DIM), dtype=np.float32)
    s_seq = collector.add_sequence_sample("HELLO", seq, quality_score=0.85)
    assert len(collector.samples) == 5
    assert collector.delete_sample(s_seq.sample_id) is True
    assert len(collector.samples) == 4

    # Export .npz
    out_npz_path = tmp_path / "exported_user.npz"
    export_summary = collector.export_static_dataset(out_npz_path)
    assert out_npz_path.exists()
    assert export_summary["total_samples"] == 4
    with np.load(out_npz_path, allow_pickle=False) as arc:
        assert len(arc["X_train"]) + len(arc["X_val"]) == 4

    # Train isolated experimental user model without touching production weights
    exp_model = tmp_path / "exp_user_model.joblib"
    report = collector.train_experimental_user_model(
        base_dataset_path=tmp_path / "nonexistent_base.npz",
        base_model_path=None,
        output_model_path=exp_model,
    )
    assert exp_model.exists()
    assert report["user_samples"] == 4
    assert report["after_user_accuracy"] is not None

    trained_model = Path("models/asl_alphabet_model.joblib")
    if trained_model.exists():
        info = export_to_numpy_weights(
            model_path=trained_model,
            output_npz=tmp_path / "weights.npz",
        )
        assert Path(info["npz_path"]).exists()
        assert Path(info["json_path"]).exists()
