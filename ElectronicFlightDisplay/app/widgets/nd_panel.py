# -*- coding: utf-8 -*-
"""导航显示（ND）区域：玫瑰图（主）+ 下方纵向剖面 VSD，垂直比例约 3:1（VSD ≤ 约 1/4）。"""

from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import QVBoxLayout, QWidget

from app.widgets.instruments import NavigationDisplay, VerticalSituationDisplay


def build_nd_panel(win: Any) -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(1, 1, 3, 1)
    layout.setSpacing(2)

    win.nd = NavigationDisplay()
    win.nd.setMinimumSize(160, 120)
    layout.addWidget(win.nd, stretch=3)

    win.vsd = VerticalSituationDisplay()
    win.vsd.setMinimumHeight(64)
    layout.addWidget(win.vsd, stretch=1)

    panel.setMinimumWidth(400)
    panel.setMinimumHeight(200)
    return panel
