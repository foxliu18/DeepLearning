# -*- coding: utf-8 -*-
"""导航显示（ND）区域。"""

from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from app.widgets.instruments import NavigationDisplay, VerticalSituationDisplay


def build_nd_panel(win: Any) -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(1, 1, 3, 1)
    layout.setSpacing(2)

    pol = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    win.nd = NavigationDisplay()
    win.nd.setMinimumSize(160, 80)
    win.nd.setSizePolicy(pol)

    win.vsd = VerticalSituationDisplay()
    win.vsd.setMinimumSize(120, 56)
    win.vsd.setSizePolicy(pol)

    # 玫瑰图在上、VSD 在下；与 PFD 同列时由父布局赋予相同总高度，按比例分配内部高度
    layout.addWidget(win.nd, stretch=5)
    layout.addWidget(win.vsd, stretch=2)

    panel.setMinimumWidth(400)
    panel.setMinimumHeight(200)
    return panel
