# -*- coding: utf-8 -*-
"""右列：EICAS + 完整指令与回报日志。"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.widgets.mission_panels import CommandSendPanel, EicasPanel


def build_right_column(win: Any) -> QWidget:
    """右列：紧凑 EICAS（限高）+ 指令/日志面板（占剩余高度）；列宽限制在侧栏范围。"""
    w = QWidget()
    vl = QVBoxLayout(w)
    vl.setContentsMargins(4, 1, 2, 1)
    vl.setSpacing(6)

    win.eicas_panel = EicasPanel(compact=True)
    win.eicas_panel.setMinimumHeight(132)
    win.eicas_panel.setMaximumHeight(220)
    vl.addWidget(win.eicas_panel, 0, Qt.AlignmentFlag.AlignTop)

    win.command_panel = CommandSendPanel()
    vl.addWidget(win.command_panel, stretch=1)

    w.setMinimumWidth(380)
    w.setMaximumWidth(520)
    return w
