# -*- coding: utf-8 -*-
"""主飞行显示（PFD）区域：FMA、空速带、姿态、高度带、侧滑与航向带。"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from app.widgets.instruments import (
    AttitudeIndicator,
    HeadingTape,
    SlipSkidBall,
    VerticalTape,
)


def build_pfd_panel(win: Any) -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(1, 1, 3, 1)
    layout.setSpacing(2)

    fma = QHBoxLayout()
    fma.setSpacing(3)
    for txt in ("N1", "LNAV", "VNAV PTH"):
        box = QFrame()
        box.setStyleSheet(
            "background-color:#2a2c30; border:1px solid #4a4d55; border-radius:2px;"
        )
        bl = QVBoxLayout(box)
        bl.setContentsMargins(2, 1, 2, 1)
        lbl = QLabel(txt)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        lbl.setStyleSheet("color:#40c860;")
        bl.addWidget(lbl)
        fma.addWidget(box, stretch=1)
    layout.addLayout(fma)

    row = QHBoxLayout()
    row.setSpacing(4)

    win.tape_ias = VerticalTape("IAS", "kt", profile="boeing_ias")
    win.tape_ias.configure(10.0, 40.0, 340.0)

    win.attitude = AttitudeIndicator()
    win.attitude.setMinimumSize(160, 120)

    win.tape_alt = VerticalTape("ALT", "ft", profile="boeing_alt")
    win.tape_alt.configure(100.0, -500.0, 20000.0)

    row.addWidget(win.tape_ias)
    row.addWidget(win.attitude, stretch=1)
    row.addWidget(win.tape_alt)
    layout.addLayout(row, stretch=1)

    bottom = QVBoxLayout()
    bottom.setSpacing(4)
    win.heading = HeadingTape()
    win.heading.set_boeing_style(True)
    win.heading.setMinimumHeight(56)
    win.heading.setFixedHeight(92)
    win.slip = SlipSkidBall()
    bottom.addWidget(win.heading)
    bottom.addWidget(win.slip, alignment=Qt.AlignmentFlag.AlignHCenter)
    layout.addLayout(bottom)

    panel.setMinimumWidth(440)
    panel.setMinimumHeight(200)
    return panel
