# -*- coding: utf-8 -*-
"""左列：飞行阶段、遥测、发动机综合。"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.widgets.mission_panels import EngineLeftStack, FlightPhasePanel, TelemetryPanel


def build_left_column(win: Any) -> QWidget:
    """左列：阶段条（限高）+ 遥测（可拉伸）+ 发动机栈（大 stretch）。"""
    w = QWidget()
    vl = QVBoxLayout(w)
    vl.setContentsMargins(2, 2, 6, 2)
    vl.setSpacing(6)

    win.phase_panel = FlightPhasePanel()
    win.phase_panel.setMaximumHeight(100)
    win.phase_panel.setMinimumHeight(84)
    vl.addWidget(win.phase_panel, 0)

    win.telemetry_panel = TelemetryPanel()
    vl.addWidget(win.telemetry_panel, stretch=2)

    win.engine_stack = EngineLeftStack()
    win.engine_stack.setMinimumHeight(420)
    vl.addWidget(win.engine_stack, stretch=3)

    w.setFixedWidth(356)  # 左列总宽固定，避免挤占中间 PFD|ND
    return w
