# -*- coding: utf-8 -*-
"""
军用座舱 / MFD 常用配色与对比度取向（参考 MIL-STD-3009 等显控可读性要求，
结合夜视兼容场景下常见的深底、高对比、告警分级色）。
用于 QApplication 级样式与控件调色。
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette

# 窗口 / 面板背景（深绿黑系，夜视友好取向）
BG_WINDOW = "#060806"
BG_PANEL = "#0a100c"
BG_INSET = "#040604"
# 边框：常态暗、高亮略亮绿
BORDER_DIM = "#2a4034"
BORDER_HI = "#4a7058"
# 正文与标题字色
TEXT_PRIMARY = "#dce6dc"
TEXT_SECOND = "#8a9a88"
TEXT_TITLE = "#a8c0a8"

# CAS / EICAS 分级色（告警 > 注意 > 提示 > 状态）
CAS_WARNING = "#ff3030"
CAS_CAUTION = "#f0a820"
CAS_ADVISORY = "#40c8e8"
CAS_STATUS = "#58c070"

# 全局 QSS：与 QPalette 互补，统一 QWidget/按钮/列表/分割条等
MIL_QSS = f"""
QMainWindow, QWidget {{
  background-color: {BG_WINDOW};
  color: {TEXT_PRIMARY};
}}
QLabel {{
  color: {TEXT_PRIMARY};
}}
QFrame#MilPanel {{
  background-color: {BG_PANEL};
  border: 2px solid {BORDER_DIM};
  border-radius: 2px;
}}
QFrame#MilInset {{
  background-color: {BG_INSET};
  border: 1px solid {BORDER_DIM};
  border-radius: 2px;
}}
QPushButton {{
  background-color: #121a14;
  border: 2px solid {BORDER_HI};
  color: {TEXT_PRIMARY};
  padding: 4px 8px;
  font-weight: 600;
  min-height: 24px;
}}
QPushButton:hover {{
  border-color: #5a8868;
  background-color: #1a241c;
}}
QPushButton:pressed {{
  background-color: #0c100c;
}}
QPushButton#MilDanger {{
  border-color: #804040;
  color: {CAS_WARNING};
  background-color: #1a0c0c;
}}
QPlainTextEdit, QTextEdit {{
  background-color: {BG_INSET};
  color: #b8d4b8;
  border: 1px solid {BORDER_DIM};
  selection-background-color: #2a4838;
  font-family: Consolas, "Courier New", monospace;
  font-size: 11pt;
}}
QListWidget {{
  background-color: {BG_INSET};
  border: 1px solid {BORDER_DIM};
  font-family: Consolas, "Courier New", monospace;
  font-size: 11pt;
  padding: 4px;
}}
QSplitter::handle {{
  background-color: {BORDER_DIM};
  width: 4px;
}}
"""


def apply_mil_palette(app) -> None:
    """设置 QPalette（底层角色）并叠加 MIL_QSS（细粒度控件样式）。"""
    pal = QPalette()
    # 下列角色供未单独写 QSS 的控件回退使用（与 MIL_QSS 同色阶）
    pal.setColor(QPalette.ColorRole.Window, QColor(6, 8, 6))  # 窗口底
    pal.setColor(QPalette.ColorRole.WindowText, QColor(220, 230, 220))
    pal.setColor(QPalette.ColorRole.Base, QColor(4, 6, 4))  # 输入区底
    pal.setColor(QPalette.ColorRole.Text, QColor(200, 220, 200))
    pal.setColor(QPalette.ColorRole.Button, QColor(18, 26, 20))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(220, 230, 220))
    app.setPalette(pal)
    app.setStyleSheet(MIL_QSS)
