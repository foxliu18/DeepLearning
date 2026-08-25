# -*- coding: utf-8 -*-
"""主飞行显示（PFD）区域：FMA、空速带、姿态、高度带、侧滑与航向带。"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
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
    """组装 PFD：自上而下 FMA → 三列仪表 → 航向带+侧滑球。"""
    panel = QWidget()
    layout = QVBoxLayout(panel)
    # 外边距：右略大，与 ND 列分隔时视觉对齐
    layout.setContentsMargins(1, 1, 3, 1)
    layout.setSpacing(2)

    # ---------- 顶行 FMA：三格等宽，深灰底 + 绿色字（类波音 FMA 风格）----------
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
        lbl.setFont(QFont("B612", 8, QFont.Weight.Bold))
        lbl.setStyleSheet("color:#40c860;")  # 模式/状态高亮绿
        bl.addWidget(lbl)
        fma.addWidget(box, stretch=1)
    layout.addLayout(fma)

    # ---------- 中间行：IAS 带 | ADI（可伸缩）| ALT 带 ----------
    row = QHBoxLayout()
    row.setSpacing(4)

    win.tape_ias = VerticalTape("IAS", "kt", profile="boeing_ias")
    # 主刻度 10kt，量程 40~340（与 instruments 内刻度绘制一致）
    win.tape_ias.configure(10.0, 40.0, 340.0)

    win.attitude = AttitudeIndicator()
    win.attitude.setMinimumSize(160, 120)  # ADI 最小可辨尺寸

    win.tape_alt = VerticalTape("ALT", "ft", profile="boeing_alt")
    win.tape_alt.configure(100.0, -500.0, 20000.0)

    row.addWidget(win.tape_ias)
    row.addWidget(win.attitude, stretch=1)  # ADI 占中间剩余宽度
    row.addWidget(win.tape_alt)
    layout.addLayout(row, stretch=1)

    # ---------- 底区：航向弧带在上、侧滑球在下（纵向堆叠）----------
    bottom = QVBoxLayout()
    bottom.setSpacing(4)
    win.heading = HeadingTape()
    win.heading.set_boeing_style(True)
    win.heading.setMinimumHeight(56)
    win.heading.setFixedHeight(92)  # 加高以容纳圆弧刻度与数字
    win.slip = SlipSkidBall()
    bottom.addWidget(win.heading)
    bottom.addWidget(win.slip, alignment=Qt.AlignmentFlag.AlignHCenter)  # 小球在航向带下居中

    layout.addLayout(bottom)

    panel.setMinimumWidth(440)
    panel.setMinimumHeight(200)
    return panel
