# -*- coding: utf-8 -*-
"""导航显示（ND）区域。"""

from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import QVBoxLayout, QWidget

from app.widgets.instruments import NavigationDisplay


def build_nd_panel(win: Any) -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(1, 1, 3, 1)
    layout.setSpacing(0)

    win.nd = NavigationDisplay()
    win.nd.setMinimumSize(160, 120)
    layout.addWidget(win.nd, stretch=1)

    panel.setMinimumWidth(400)
    panel.setMinimumHeight(200)
    return panel
