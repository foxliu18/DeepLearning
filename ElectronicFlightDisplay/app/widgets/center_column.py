# -*- coding: utf-8 -*-
"""中间列：上 3/4 PFD|ND，下 1/4 分标签快捷控制条。"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QWidget

from app.widgets.center_ratio import CenterRatioColumn
from app.widgets.control_strip import create_control_strip
from app.widgets.nd_panel import build_nd_panel
from app.widgets.pfd_panel import build_pfd_panel


def build_center_column(win: Any) -> QWidget:
    """中间列：横向 PFD|ND（同高、等比伸缩），下为分标签控制条（高度由 CenterRatioColumn 锁 1/4）。"""
    top = QWidget()
    h = QHBoxLayout(top)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    pf = build_pfd_panel(win)
    nd = build_nd_panel(win)
    pol = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    pf.setSizePolicy(pol)
    nd.setSizePolicy(pol)
    h.addWidget(pf, stretch=1)
    h.addWidget(nd, stretch=1)

    control_w, bridge = create_control_strip(win)
    win.center_command_bridge = bridge
    return CenterRatioColumn(top, control_w)
