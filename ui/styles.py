"""Dark theme color palette and Qt stylesheet for SIX SEVEN."""

from __future__ import annotations

PALETTE = {
    "bg_root": "#090B11",
    "bg_card": "#111522",
    "bg_elevated": "#181E30",
    "bg_input": "#1E253B",
    "border": "#262F4A",
    "border_glow": "#3B82F6",
    "text_primary": "#F4F7FF",
    "text_secondary": "#9CA8C7",
    "text_muted": "#647091",
    "electric_blue": "#00D4FF",
    "blue": "#3B82F6",
    "purple": "#8B5CF6",
    "neon_purple": "#A855F7",
    "emerald": "#22C55E",
    "amber": "#F59E0B",
    "rose": "#EF4444",
}

DARK_STYLESHEET = f"""
QMainWindow, QDialog, QWidget {{
    background-color: {PALETTE["bg_root"]};
    color: {PALETTE["text_primary"]};
    font-family: "SF Pro Display", "SF Pro Text", -apple-system, "Helvetica Neue", sans-serif;
    font-size: 13px;
}}

QFrame#Card {{
    background-color: {PALETTE["bg_card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 14px;
}}

QFrame#HeaderBar {{
    background-color: {PALETTE["bg_card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 14px;
}}

QLabel#AppTitle {{
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 1.5px;
    color: {PALETTE["text_primary"]};
    background: transparent;
}}

QLabel#AppSubtitle {{
    font-size: 12px;
    font-weight: 500;
    color: {PALETTE["electric_blue"]};
    background: transparent;
}}

QLabel#CardTitle {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    color: {PALETTE["text_secondary"]};
    background: transparent;
}}

QLabel#DetectedHeadline {{
    font-size: 18px;
    font-weight: 800;
    color: {PALETTE["text_primary"]};
    background: transparent;
}}

QLabel#DetectedSub {{
    font-size: 12px;
    color: {PALETTE["text_secondary"]};
    background: transparent;
}}

QLabel#StatusPill {{
    padding: 5px 12px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 600;
    background-color: {PALETTE["bg_elevated"]};
    border: 1px solid {PALETTE["border"]};
    color: {PALETTE["text_secondary"]};
}}

QPushButton {{
    background-color: {PALETTE["bg_elevated"]};
    color: {PALETTE["text_primary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
    padding: 8px 14px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {PALETTE["bg_input"]};
    border-color: {PALETTE["blue"]};
}}

QPushButton:pressed {{
    background-color: #131828;
}}

QPushButton:disabled {{
    color: {PALETTE["text_muted"]};
    background-color: #0E111B;
    border-color: #1A2033;
}}

QPushButton#PrimaryButton {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {PALETTE["blue"]}, stop:1 {PALETTE["purple"]});
    border: none;
    color: #FFFFFF;
    font-weight: 700;
}}

QPushButton#PrimaryButton:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #4F93FF, stop:1 #9E70FF);
}}

QPushButton#DangerButton {{
    background-color: rgba(239, 68, 68, 0.16);
    border: 1px solid rgba(239, 68, 68, 0.55);
    color: #FCA5A5;
}}

QPushButton#DangerButton:hover {{
    background-color: rgba(239, 68, 68, 0.28);
}}

QPushButton#ModeButton {{
    background-color: {PALETTE["bg_elevated"]};
    border: 1px solid {PALETTE["border"]};
    color: {PALETTE["text_secondary"]};
    padding: 9px 10px;
}}

QPushButton#ModeButton:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 rgba(0, 212, 255, 0.22), stop:1 rgba(168, 85, 247, 0.26));
    border: 1px solid {PALETTE["electric_blue"]};
    color: {PALETTE["text_primary"]};
}}

QProgressBar {{
    background-color: {PALETTE["bg_elevated"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
    height: 10px;
    text-align: center;
}}

QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {PALETTE["electric_blue"]}, stop:1 {PALETTE["neon_purple"]});
    border-radius: 5px;
}}

QComboBox, QDoubleSpinBox, QSpinBox {{
    background-color: {PALETTE["bg_input"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 8px;
    padding: 5px 10px;
    color: {PALETTE["text_primary"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QSlider::groove:horizontal {{
    height: 6px;
    background: {PALETTE["bg_elevated"]};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: {PALETTE["electric_blue"]};
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}}

QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {PALETTE["blue"]}, stop:1 {PALETTE["neon_purple"]});
    border-radius: 3px;
}}

QCheckBox {{
    spacing: 8px;
    color: {PALETTE["text_primary"]};
    background: transparent;
}}

QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border-radius: 5px;
    border: 1px solid {PALETTE["border"]};
    background-color: {PALETTE["bg_input"]};
}}

QCheckBox::indicator:checked {{
    background-color: {PALETTE["purple"]};
    border-color: {PALETTE["electric_blue"]};
}}

QListWidget {{
    background-color: {PALETTE["bg_elevated"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
    padding: 6px;
    outline: none;
}}

QListWidget::item {{
    padding: 7px 10px;
    border-radius: 8px;
    margin-bottom: 3px;
    color: {PALETTE["text_primary"]};
}}

QListWidget::item:selected {{
    background-color: rgba(59, 130, 246, 0.25);
}}

QScrollArea {{
    border: none;
    background: transparent;
}}
"""
