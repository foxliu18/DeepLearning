# -*- coding: utf-8 -*-
"""导航显示（ND）区域。"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from app.widgets.instruments import NavigationDisplay, VerticalSituationDisplay


def build_nd_panel(win: Any) -> QWidget:
    """ND 列：上为平面玫瑰图，下为 VSD 垂直剖面；与 PFD 同高时由 stretch 分配上下比例。"""
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(1, 1, 3, 1)
    layout.setSpacing(2)

    # 两控件随列高伸缩，保证与中间列「上 3/4」区域同高时填满高度
    pol = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    win.nd = NavigationDisplay()
    win.nd.setMinimumSize(160, 80)  # 玫瑰图最小尺寸（与 VSD 共享列高）
    win.nd.setSizePolicy(pol)

    win.vsd = VerticalSituationDisplay()
    win.vsd.setMinimumSize(120, 56)  # 剖面条最小高度
    win.vsd.setSizePolicy(pol)

    # stretch 5:2 ≈ 上 71% / 下 29%，玫瑰为主、VSD 为辅助条带
    layout.addWidget(win.nd, stretch=5)
    layout.addWidget(win.vsd, stretch=2)

    panel.setMinimumWidth(400)
    panel.setMinimumHeight(200)
    return panel
