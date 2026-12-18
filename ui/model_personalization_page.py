"""Model & Personalization view for adaptive ASL calibration and local data collection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.config import (
    AppConfig,
    DEFAULT_ASL_EVAL_REPORT_PATH,
    DEFAULT_ASL_EXPERIMENTAL_MODEL_PATH,
)
from asl.data_collector import ASLDataCollector
from asl.dynamic_vocabulary import DYNAMIC_VOCABULARY_WORDS, DynamicVocabularyClassifier
from asl.models import ASLModelStatus, ASLRecognitionResult
from asl.personalization import ASLPersonalizer
from ui.styles import PALETTE

_STATIC_CALIBRATION_LETTERS: tuple[str, ...] = tuple(
    c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in ("J", "Z")
)


class ModelPersonalizationPage(QWidget):
    """Dedicated page for model status, user-specific calibration, and dataset collection."""

    capture_calibration_clicked = Signal(str)  # selected letter
    capture_collection_clicked = Signal(str)  # selected label
    personalization_changed = Signal()
    reload_model_clicked = Signal()
    select_model_clicked = Signal()

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self.personalizer = ASLPersonalizer(
            storage_path=config.asl.personalization_path,
            blend_weight=config.asl.personalization_blend_weight,
        )
        self.collector = ASLDataCollector()
        self.dynamic_clf = DynamicVocabularyClassifier(config.asl.dynamic_model_path)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)

        # Card 1: Base Model & Dynamic Vocabulary Status
        m_card = QFrame()
        m_card.setObjectName("Card")
        m_lay = QVBoxLayout(m_card)
        m_lay.setContentsMargins(16, 14, 16, 14)
        m_lay.setSpacing(8)

        m_hdr = QHBoxLayout()
        m_title = QLabel("Sign Recognition Model Status & Coming Soon Features")
        m_title.setObjectName("CardHeading")
        self.base_status_pill = QLabel("CHECKING...")
        self._style_pill(self.base_status_pill, PALETTE["text_secondary"], PALETTE["bg_secondary"])
        m_hdr.addWidget(m_title)
        m_hdr.addStretch()
        m_hdr.addWidget(self.base_status_pill)
        m_lay.addLayout(m_hdr)

        self.base_info_lbl = QLabel("Base Alphabet Model: Checking...")
        self.base_info_lbl.setWordWrap(True)
        self.base_info_lbl.setObjectName("MutedText")
        self.eval_summary_lbl = QLabel("")
        self.eval_summary_lbl.setWordWrap(True)
        self.eval_summary_lbl.setObjectName("MutedText")
        self.dynamic_status_lbl = QLabel("")
        self.dynamic_status_lbl.setWordWrap(True)
        self.dynamic_status_lbl.setObjectName("MutedText")

        m_btn_row = QHBoxLayout()
        self.select_model_btn = QPushButton("Select Base Model...")
        self.select_model_btn.clicked.connect(self.select_model_clicked.emit)
        self.reload_model_btn = QPushButton("Reload Model")
        self.reload_model_btn.clicked.connect(self.reload_model_clicked.emit)
        m_btn_row.addWidget(self.select_model_btn)
        m_btn_row.addWidget(self.reload_model_btn)
        m_btn_row.addStretch()

        m_lay.addWidget(self.base_info_lbl)
        m_lay.addWidget(self.eval_summary_lbl)
        m_lay.addWidget(self.dynamic_status_lbl)
        m_lay.addLayout(m_btn_row)
        layout.addWidget(m_card)

        # Card 2: Adaptive User-Specific Personalization (Phase 4)
        p_card = QFrame()
        p_card.setObjectName("Card")
        p_lay = QVBoxLayout(p_card)
        p_lay.setContentsMargins(16, 14, 16, 14)
        p_lay.setSpacing(10)

        p_hdr = QHBoxLayout()
        p_title = QLabel("Personalize Signora to Your Hand")
        p_title.setObjectName("CardHeading")
        self.pers_count_pill = QLabel("0 Signs Practiced")
        self._style_pill(self.pers_count_pill, PALETTE["primary_blue"], PALETTE["light_blue"])
        p_hdr.addWidget(p_title)
        p_hdr.addStretch()
        p_hdr.addWidget(self.pers_count_pill)
        p_lay.addLayout(p_hdr)

        p_desc = QLabel(
            "Signora can learn how your hand naturally makes a sign without changing the base model. "
            "Practice a letter a few times (at least 3 consistent captures) to help Signora adapt to your hand."
        )
        p_desc.setWordWrap(True)
        p_desc.setObjectName("MutedText")
        p_lay.addWidget(p_desc)

        p_ctrl = QHBoxLayout()
        p_ctrl.setSpacing(8)
        self.cal_letter_combo = QComboBox()
        self.cal_letter_combo.addItems(list(_STATIC_CALIBRATION_LETTERS))
        self.capture_cal_btn = QPushButton("Capture 5 Live Samples")
        self.capture_cal_btn.setObjectName("PrimaryButton")
        self.capture_cal_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.capture_cal_btn.clicked.connect(
            lambda: self.capture_calibration_clicked.emit(self.cal_letter_combo.currentText())
        )
        self.remove_cal_btn = QPushButton("Remove Letter")
        self.remove_cal_btn.clicked.connect(self._on_remove_letter)
        self.reset_cal_btn = QPushButton("Reset All Personalization")
        self.reset_cal_btn.setObjectName("DangerButton")
        self.reset_cal_btn.clicked.connect(self._on_reset_personalization)

        p_ctrl.addWidget(QLabel("Letter:"))
        p_ctrl.addWidget(self.cal_letter_combo)
        p_ctrl.addWidget(self.capture_cal_btn)
        p_ctrl.addWidget(self.remove_cal_btn)
        p_ctrl.addWidget(self.reset_cal_btn)
        p_ctrl.addStretch()
        p_lay.addLayout(p_ctrl)

        self.pers_feedback_lbl = QLabel(
            "Turn on the camera in Sign Reader or Practice, hold your letter steady, then click Capture."
        )
        self.pers_feedback_lbl.setWordWrap(True)
        self.pers_letters_lbl = QLabel("Signs you've practiced: None")
        self.pers_letters_lbl.setObjectName("MutedText")
        self.live_compare_lbl = QLabel("Live comparison: Waiting for hand detection...")
        self.live_compare_lbl.setObjectName("MutedText")

        p_lay.addWidget(self.pers_feedback_lbl)
        p_lay.addWidget(self.pers_letters_lbl)
        p_lay.addWidget(self.live_compare_lbl)
        layout.addWidget(p_card)

        # Card 3: Dataset Collection & Experimental User Training (Phase 12)
        d_card = QFrame()
        d_card.setObjectName("Card")
        d_lay = QVBoxLayout(d_card)
        d_lay.setContentsMargins(16, 14, 16, 14)
        d_lay.setSpacing(10)

        d_hdr = QHBoxLayout()
        d_title = QLabel("Try Advanced Learning Tools (Dataset Recording & Experimental Model)")
        d_title.setObjectName("CardHeading")
        self.sample_count_pill = QLabel("0 Samples")
        self._style_pill(self.sample_count_pill, PALETTE["text_secondary"], PALETTE["bg_secondary"])
        d_hdr.addWidget(d_title)
        d_hdr.addStretch()
        d_hdr.addWidget(self.sample_count_pill)
        d_lay.addLayout(d_hdr)

        d_desc = QLabel(
            "Record labeled static landmark samples from the live webcam, inspect/remove flawed captures, "
            "export .npz datasets, or train an isolated experimental user model (never overwrites production)."
        )
        d_desc.setWordWrap(True)
        d_desc.setObjectName("MutedText")
        d_lay.addWidget(d_desc)

        d_ctrl = QHBoxLayout()
        d_ctrl.setSpacing(8)
        self.collect_label_combo = QComboBox()
        self.collect_label_combo.addItems(list(_STATIC_CALIBRATION_LETTERS) + list(DYNAMIC_VOCABULARY_WORDS))
        self.record_sample_btn = QPushButton("Record Live Sample")
        self.record_sample_btn.setObjectName("PrimaryButton")
        self.record_sample_btn.clicked.connect(
            lambda: self.capture_collection_clicked.emit(self.collect_label_combo.currentText())
        )
        self.delete_sample_btn = QPushButton("Remove Selected")
        self.delete_sample_btn.clicked.connect(self._on_delete_selected_sample)
        self.export_ds_btn = QPushButton("Export .npz...")
        self.export_ds_btn.clicked.connect(self._on_export_dataset)
        self.train_exp_btn = QPushButton("Train Experimental Model")
        self.train_exp_btn.clicked.connect(self._on_train_experimental)

        d_ctrl.addWidget(QLabel("Label:"))
        d_ctrl.addWidget(self.collect_label_combo)
        d_ctrl.addWidget(self.record_sample_btn)
        d_ctrl.addWidget(self.delete_sample_btn)
        d_ctrl.addWidget(self.export_ds_btn)
        d_ctrl.addWidget(self.train_exp_btn)
        d_ctrl.addStretch()
        d_lay.addLayout(d_ctrl)

        self.sample_list = QListWidget()
        self.sample_list.setMaximumHeight(165)
        self.exp_status_lbl = QLabel("Experimental training results will appear here.")
        self.exp_status_lbl.setWordWrap(True)
        self.exp_status_lbl.setObjectName("MutedText")

        d_lay.addWidget(self.sample_list)
        d_lay.addWidget(self.exp_status_lbl)
        layout.addWidget(d_card)

        layout.addStretch()
        scroll.setWidget(body)
        outer.addWidget(scroll)

        self.refresh_all()

    def refresh_all(self) -> None:
        self.personalizer.load()
        letters = self.personalizer.calibrated_letters
        self.pers_count_pill.setText(f"{len(letters)} Signs Practiced")
        self.pers_letters_lbl.setText(
            f"Signs you've practiced: {', '.join(letters)}" if letters else "Signs you've practiced: None"
        )

        # Dynamic vocabulary status
        dinfo = self.dynamic_clf.load(self._config.asl.dynamic_model_path)
        if dinfo.is_loaded:
            self.dynamic_status_lbl.setText(f"Experimental Dynamic Vocabulary: {dinfo.status_text}")
        else:
            self.dynamic_status_lbl.setText(
                "Experimental Sign Recognition (HELLO, THANK YOU, PLEASE, HELP, YES, NO, SORRY, GOOD, BAD): "
                "Coming soon — This feature is still being developed (model not available yet)."
            )

        # Evaluation report summary if saved
        eval_path = Path(DEFAULT_ASL_EVAL_REPORT_PATH)
        if eval_path.exists():
            try:
                rep = json.loads(eval_path.read_text(encoding="utf-8"))
                acc = float(rep.get("accuracy", 0.0)) * 100.0
                oov = float(rep.get("oov_rejection_rate", 0.0)) * 100.0
                lat = float(rep.get("mean_latency_ms", 0.0))
                self.eval_summary_lbl.setText(
                    f"Latest Held-Out Evaluation ({rep.get('split', 'test')}): "
                    f"Accuracy {acc:.2f}% | OOV Rejection {oov:.1f}% | Latency {lat:.2f} ms"
                )
            except Exception:
                self.eval_summary_lbl.setText("")
        else:
            self.eval_summary_lbl.setText("")

        # Collected samples list
        self.collector.load()
        self.sample_list.clear()
        for sample in reversed(self.collector.samples):
            item = QListWidgetItem(
                f"{sample.sample_id}  |  {sample.label}  ({sample.kind}, quality={sample.quality_score:.2f})"
            )
            item.setData(Qt.ItemDataRole.UserRole, sample.sample_id)
            self.sample_list.addItem(item)
        self.sample_count_pill.setText(f"{len(self.collector.samples)} Samples")

    def set_model_status(self, status: ASLModelStatus, message: str) -> None:
        is_ok = status == ASLModelStatus.MODEL_LOADED
        self.base_status_pill.setText(status.value)
        self._style_pill(
            self.base_status_pill,
            PALETTE["success"] if is_ok else PALETTE["error"],
            PALETTE["success_bg"] if is_ok else PALETTE["error_bg"],
        )
        self.base_info_lbl.setText(f"Base Alphabet Model: {message}")

    def update_live_comparison(self, result: ASLRecognitionResult) -> None:
        if result.baseline_letter:
            bp = int(round(result.baseline_confidence * 100))
            cp = int(round(result.confidence * 100))
            mode_tag = "Personalized active" if result.personalized_used else "Base model only"
            self.live_compare_lbl.setText(
                f"Live Comparison ({mode_tag}): Base = {result.baseline_letter} ({bp}%)  |  "
                f"Final = {result.current_letter or '—'} ({cp}%) [{result.confidence_tier.value}]"
            )

    def apply_captured_calibration_samples(self, letter: str, samples: list) -> None:
        outcome = self.personalizer.calibrate_letter(letter, samples)
        color = PALETTE["success"] if outcome.success else PALETTE["error"]
        self.pers_feedback_lbl.setText(outcome.message)
        self.pers_feedback_lbl.setStyleSheet(f"color: {color}; font-weight: 600;")
        self.refresh_all()
        self.personalization_changed.emit()

    def apply_captured_collection_sample(self, label: str, samples: list) -> None:
        if not samples:
            self.exp_status_lbl.setText("No valid hand landmarks detected to record.")
            return
        added = 0
        for feat in samples:
            self.collector.add_static_sample(label=label, features=feat, quality_score=1.0)
            added += 1
        self.exp_status_lbl.setText(f"Recorded {added} static sample(s) for '{label}'.")
        self.refresh_all()

    def _on_remove_letter(self) -> None:
        letter = self.cal_letter_combo.currentText()
        if self.personalizer.remove_letter(letter):
            self.pers_feedback_lbl.setText(f"Removed personalization profile for '{letter}'.")
            self.pers_feedback_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']};")
            self.refresh_all()
            self.personalization_changed.emit()
        else:
            self.pers_feedback_lbl.setText(f"No personalization profile stored for '{letter}'.")

    def _on_reset_personalization(self) -> None:
        reply = QMessageBox.question(
            self,
            "Reset Personalization",
            "Remove all user-calibrated ASL letter prototypes? The base model remains untouched.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.personalizer.reset()
            self.pers_feedback_lbl.setText("All user personalization profiles cleared.")
            self.pers_feedback_lbl.setStyleSheet(f"color: {PALETTE['text_secondary']};")
            self.refresh_all()
            self.personalization_changed.emit()

    def _on_delete_selected_sample(self) -> None:
        item = self.sample_list.currentItem()
        if item is None:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        if sid and self.collector.delete_sample(str(sid)):
            self.exp_status_lbl.setText(f"Removed sample {sid}.")
            self.refresh_all()

    def _on_export_dataset(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Collected Static Dataset",
            "data/user_collected_asl.npz",
            "NumPy Archive (*.npz)",
        )
        if not path:
            return
        try:
            summary = self.collector.export_static_dataset(Path(path))
            self.exp_status_lbl.setText(
                f"Exported {summary['total_samples']} samples ({summary['num_classes']} classes) to {path}"
            )
        except Exception as exc:
            self.exp_status_lbl.setText(f"Export error: {exc}")

    def _on_train_experimental(self) -> None:
        try:
            report = self.collector.train_experimental_user_model(
                base_dataset_path=Path("data/asl_prepared.npz"),
                base_model_path=Path(self._config.asl.model_path),
                output_model_path=Path(DEFAULT_ASL_EXPERIMENTAL_MODEL_PATH),
            )
            before = report.get("before_user_accuracy")
            after = report.get("after_user_accuracy")
            val_acc = report.get("val_accuracy")
            before_txt = f"{before * 100:.1f}%" if isinstance(before, float) else "N/A"
            after_txt = f"{after * 100:.1f}%" if isinstance(after, float) else "N/A"
            val_txt = f" | held-out val {val_acc * 100:.1f}%" if isinstance(val_acc, float) else ""
            self.exp_status_lbl.setText(
                f"Trained isolated experimental model ({report['output_model_path']}). "
                f"User-sample accuracy: before {before_txt} -> after {after_txt} "
                f"({report['user_samples']} user samples{val_txt})."
            )
        except Exception as exc:
            self.exp_status_lbl.setText(f"Experimental training failed: {exc}")

    @staticmethod
    def _style_pill(label: QLabel, fg: str, bg: str) -> None:
        label.setStyleSheet(
            f"padding: 4px 10px; border-radius: 5px; font-size: 11px; font-weight: 600; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {PALETTE['border']};"
        )
