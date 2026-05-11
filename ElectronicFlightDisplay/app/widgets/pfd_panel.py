# -*- coding: utf-8 -*-
"""主飞行显示（PFD）区域：FMA、空速带、姿态（天地球高度受控）、高度带、侧滑与航向带。

航向带 + 侧滑条合计高度 ≤ 面板约 24%；主条（ tapes+ADI ）为主；姿态球高度 ≤ 主条高度的 ~58%。
"""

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

_FMA_H = 26


class PfdPanel(QWidget):
    """带尺寸策略：压缩天地球、为航向刻度留出更大条带，且条带高度 ≤ 面板约 1/4。"""

    def __init__(self, win: Any):
        super().__init__()
        self._win = win
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 3, 1)
        layout.setSpacing(3)

        self._fma = QWidget()
        fma = QHBoxLayout(self._fma)
        fma.setContentsMargins(0, 0, 0, 0)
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
        layout.addWidget(self._fma)

        self._main_row = QWidget()
        row = QHBoxLayout(self._main_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        win.tape_ias = VerticalTape("IAS", "kt", profile="boeing_ias")
        win.tape_ias.configure(10.0, 40.0, 340.0)

        win.attitude = AttitudeIndicator()
        win.attitude.setMinimumSize(140, 100)

        win.tape_alt = VerticalTape("ALT", "ft", profile="boeing_alt")
        win.tape_alt.configure(100.0, -500.0, 20000.0)

        row.addWidget(win.tape_ias)
        row.addWidget(win.attitude, stretch=1, alignment=Qt.AlignmentFlag.AlignCenter)
        row.addWidget(win.tape_alt)
        layout.addWidget(self._main_row, stretch=1)

        self._bottom_wrap = QWidget()
        bottom = QHBoxLayout(self._bottom_wrap)
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(4)
        win.slip = SlipSkidBall()
        win.heading = HeadingTape()
        win.heading.set_boeing_style(True)
        bottom.addWidget(win.slip)
        bottom.addWidget(win.heading, stretch=1)
        layout.addWidget(self._bottom_wrap)

        self.setMinimumWidth(440)
        self.setMinimumHeight(200)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        h = self.height()
        if h < 100:
            return
        lay = self.layout()
        if lay is None:
            return
        m = lay.contentsMargins()
        sp = lay.spacing()
        inner = h - m.top() - m.bottom()
        bottom_h = max(48, min(int(inner * 0.24), 130))
        main_h = max(110, inner - _FMA_H - bottom_h - 2 * sp)
        self._fma.setFixedHeight(_FMA_H)
        self._main_row.setFixedHeight(main_h)
        self._bottom_wrap.setFixedHeight(bottom_h)
        # 天地球不超过主行高度的 ~58%，余量给 tapes 与上下留白，刻度区视觉更舒展
        self._win.attitude.setMaximumHeight(int(main_h * 0.58))
        slip_h = max(28, bottom_h - 6)
        self._win.slip.setFixedSize(92, slip_h)
        self._win.heading.setFixedHeight(max(40, bottom_h - 4))


def build_pfd_panel(win: Any) -> QWidget:
    return PfdPanel(win)
