"""Clean, accessible light macOS visual design system and Qt stylesheet for Signora."""

from __future__ import annotations

PALETTE = {
    "primary_blue": "#2866B5",
    "medium_blue": "#3478C9",
    "light_blue": "#EAF2FC",
    "white": "#FFFFFF",
    "bg_main": "#F4F6F9",
    "bg_secondary": "#EDF1F6",
    "text_primary": "#172435",
    "text_secondary": "#718096",
    "border": "#DFE5ED",
    "success": "#248A55",
    "success_bg": "#E9F5EE",
    "warning": "#C58A16",
    "warning_bg": "#FEF5E7",
    "error": "#C53C3C",
    "error_bg": "#FCECEC",
}

LIGHT_STYLESHEET = f"""
QMainWindow, QDialog, QWidget {{
    background-color: {PALETTE["bg_main"]};
    color: {PALETTE["text_primary"]};
    font-family: ".AppleSystemUIFont", "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
}}

QFrame#Sidebar {{
    background-color: {PALETTE["white"]};
    border-right: 1px solid {PALETTE["border"]};
}}

QFrame#TopBar {{
    background-color: {PALETTE["white"]};
    border-bottom: 1px solid {PALETTE["border"]};
}}

QFrame#InspectorPanel {{
    background-color: {PALETTE["white"]};
    border-left: 1px solid {PALETTE["border"]};
}}

QFrame#Card {{
    background-color: {PALETTE["white"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 8px;
}}

QFrame#SubCard {{
    background-color: {PALETTE["bg_secondary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
}}

QFrame#Separator {{
    background-color: {PALETTE["border"]};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}

QLabel {{
    background: transparent;
}}

QLabel#PageTitle {{
    font-size: 18px;
    font-weight: 700;
    color: {PALETTE["text_primary"]};
}}

QLabel#SectionTitle {{
    font-size: 12px;
    font-weight: 700;
    color: {PALETTE["text_secondary"]};
    text-transform: uppercase;
    letter-spacing: 0.6px;
}}

QLabel#CardHeading {{
    font-size: 14px;
    font-weight: 600;
    color: {PALETTE["text_primary"]};
}}

QLabel#MutedText {{
    font-size: 12px;
    color: {PALETTE["text_secondary"]};
}}

QLabel#ResultHeadline {{
    font-size: 28px;
    font-weight: 700;
    color: {PALETTE["primary_blue"]};
}}

QPushButton#NavButton {{
    background-color: transparent;
    color: {PALETTE["text_secondary"]};
    border: none;
    border-left: 3px solid transparent;
    border-radius: 6px;
    padding: 9px 12px;
    text-align: left;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton#NavButton:hover {{
    background-color: {PALETTE["bg_secondary"]};
    color: {PALETTE["text_primary"]};
}}

QPushButton#NavButton:checked {{
    background-color: {PALETTE["light_blue"]};
    color: {PALETTE["primary_blue"]};
    border-left: 3px solid {PALETTE["medium_blue"]};
    font-weight: 600;
}}

QPushButton {{
    background-color: {PALETTE["white"]};
    color: {PALETTE["text_primary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {PALETTE["bg_secondary"]};
    border-color: #C7D1DF;
}}

QPushButton:pressed {{
    background-color: {PALETTE["border"]};
}}

QPushButton:disabled {{
    color: {PALETTE["text_secondary"]};
    background-color: {PALETTE["bg_secondary"]};
}}

QPushButton:focus, QComboBox:focus, QLineEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 2px solid {PALETTE["primary_blue"]};
}}

QTabWidget::pane {{
    border: none;
    background: transparent;
}}

QTabBar::tab {{
    background-color: {PALETTE["white"]};
    color: {PALETTE["text_secondary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
    padding: 7px 14px;
    margin-right: 6px;
    font-weight: 500;
}}

QTabBar::tab:selected {{
    background-color: {PALETTE["light_blue"]};
    color: {PALETTE["primary_blue"]};
    border-color: {PALETTE["medium_blue"]};
    font-weight: 600;
}}

QTabBar::tab:hover:!selected {{
    background-color: {PALETTE["bg_secondary"]};
    color: {PALETTE["text_primary"]};
}}

QPushButton#PrimaryButton {{
    background-color: {PALETTE["medium_blue"]};
    color: {PALETTE["white"]};
    border: 1px solid {PALETTE["primary_blue"]};
    font-weight: 600;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {PALETTE["primary_blue"]};
}}

QPushButton#DangerButton {{
    background-color: {PALETTE["white"]};
    color: {PALETTE["error"]};
    border: 1px solid {PALETTE["error"]};
    font-weight: 600;
}}

QPushButton#DangerButton:hover {{
    background-color: {PALETTE["error_bg"]};
}}

QPushButton#ModeCard {{
    background-color: {PALETTE["white"]};
    color: {PALETTE["text_primary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 8px;
    padding: 10px 12px;
    text-align: left;
}}

QPushButton#ModeCard:hover {{
    background-color: {PALETTE["bg_secondary"]};
    border-color: {PALETTE["medium_blue"]};
}}

QPushButton#ModeCard:checked {{
    background-color: {PALETTE["light_blue"]};
    color: {PALETTE["primary_blue"]};
    border: 1px solid {PALETTE["medium_blue"]};
    font-weight: 600;
}}

QProgressBar {{
    background-color: {PALETTE["bg_secondary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 4px;
    height: 8px;
    text-align: center;
}}

QProgressBar::chunk {{
    background-color: {PALETTE["medium_blue"]};
    border-radius: 3px;
}}

QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
    background-color: {PALETTE["white"]};
    color: {PALETTE["text_primary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
    padding: 5px 10px;
}}

QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {{
    border-color: {PALETTE["medium_blue"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {PALETTE["border"]};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {PALETTE["medium_blue"]};
    border: 2px solid {PALETTE["white"]};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}}

QSlider::sub-page:horizontal {{
    background: {PALETTE["medium_blue"]};
    border-radius: 2px;
}}

QCheckBox {{
    spacing: 8px;
    color: {PALETTE["text_primary"]};
    background: transparent;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {PALETTE["border"]};
    background-color: {PALETTE["white"]};
}}

QCheckBox::indicator:checked {{
    background-color: {PALETTE["medium_blue"]};
    border-color: {PALETTE["primary_blue"]};
}}

QTableWidget {{
    background-color: {PALETTE["white"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 8px;
    gridline-color: {PALETTE["border"]};
    selection-background-color: {PALETTE["light_blue"]};
    selection-color: {PALETTE["text_primary"]};
    outline: none;
}}

QHeaderView::section {{
    background-color: {PALETTE["bg_secondary"]};
    color: {PALETTE["text_secondary"]};
    border: none;
    border-bottom: 1px solid {PALETTE["border"]};
    padding: 8px 10px;
    font-size: 12px;
    font-weight: 600;
    text-align: left;
}}

QScrollArea {{
    border: none;
    background: transparent;
}}
"""
