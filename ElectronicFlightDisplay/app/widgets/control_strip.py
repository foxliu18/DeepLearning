# -*- coding: utf-8 -*-
"""中间列底部：分标签页快捷指令（后期在 CONTROL_PAGES 中增删）。"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.mil_theme import BG_INSET, BG_PANEL, BORDER_DIM, BORDER_HI, TEXT_PRIMARY, TEXT_TITLE
from app.widgets.qml_bridge import CommandBridge

# (标签名, [(按钮文字, 指令 payload), ...])
CONTROL_PAGES: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "待飞",
        [
            ("预飞检查", "CMD PREFLIGHT CHECK"),
            ("解锁准备", "CMD ARM PREP"),
            ("惯导对准", "CMD ALIGN INS"),
            ("任务加载", "CMD LOAD MISSION"),
        ],
    ),
    (
        "起降滑行",
        [
            ("起飞", "CMD TAKEOFF"),
            ("终止起飞", "CMD ABORT TAKEOFF"),
            ("着陆", "CMD LAND"),
            ("复飞", "CMD GO AROUND"),
            ("滑行", "CMD TAXI"),
        ],
    ),
    (
        "巡航",
        [
            ("定高", "CMD ALT HOLD"),
            ("定速", "CMD SPD HOLD"),
            ("航向保持", "CMD HDG HOLD"),
            ("下一航点", "CMD GOTO NEXT"),
            ("返航", "CMD RTL"),
        ],
    ),
    (
        "传感器",
        [
            ("GPS 复位", "CMD GPS RESET"),
            ("ADS-B 开", "CMD ADSB ON"),
            ("雷达 待机", "CMD RADAR STBY"),
            ("光电 跟踪", "CMD EO TRACK"),
        ],
    ),
    (
        "动力",
        [
            ("慢车", "CMD ENG IDLE"),
            ("最大连续", "CMD ENG MCT"),
            ("自动油门", "CMD AT ON"),
            ("发动机关车", "CMD ENG SHUTDOWN"),
        ],
    ),
    (
        "电气",
        [
            ("主电源", "CMD MAIN PWR"),
            ("APU 起动", "CMD APU START"),
            ("总线 接通", "CMD BUS TIE"),
            ("应急电源", "CMD EMER PWR"),
        ],
    ),
    (
        "载荷",
        [
            ("载荷供电", "CMD PAYLOAD PWR"),
            ("吊舱 收", "CMD POD STOW"),
            ("吊舱 放", "CMD POD DEPLOY"),
            ("投送 准备", "CMD RELEASE ARM"),
        ],
    ),
]

_TAB_QSS = f"""
QTabWidget::pane {{
  border: 1px solid {BORDER_DIM};
  background: {BG_INSET};
  border-radius: 2px;
  top: -1px;
}}
QTabBar::tab {{
  background: {BG_PANEL};
  color: {TEXT_PRIMARY};
  border: 1px solid {BORDER_DIM};
  padding: 4px 10px;
  margin-right: 2px;
  font-weight: 600;
  min-height: 22px;
}}
QTabBar::tab:selected {{
  background: #1a241c;
  border-color: {BORDER_HI};
  color: {TEXT_TITLE};
}}
QTabBar::tab:hover {{
  background: #121a14;
}}
"""


class ControlStripPanel(QWidget):
    """— 多标签指令页。"""

    def __init__(self, bridge: CommandBridge, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._bridge = bridge
        self.setObjectName("ControlStripPanel")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(4)

        # title = QLabel("CONTROL")
        # title.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        # title.setStyleSheet(f"color: {TEXT_TITLE};")
        # outer.addWidget(title)

        frame = QFrame()
        frame.setStyleSheet(
            f"QFrame {{ background: {BG_PANEL}; border: 2px solid {BORDER_DIM}; border-radius: 2px; }}"
        )
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(4, 4, 4, 4)

        self._tabs = QTabWidget()
        self._tabs.setStyleSheet(_TAB_QSS)
        self._tabs.setFont(QFont("B612 Mono", 9))
        self._tabs.tabBar().setExpanding(True)
        self._tabs.setDocumentMode(True)
        self._tabs.setStyleSheet("QTabBar::tab { min-width: 158px; min-height: 30px;}")


        for tab_name, commands in CONTROL_PAGES:
            self._tabs.addTab(self._build_page(commands), tab_name)

        fl.addWidget(self._tabs)
        outer.addWidget(frame, stretch=1)

    def _build_page(self, commands: list[tuple[str, str]]) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(6, 8, 6, 8)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        cols = 4
        for i, (label, payload) in enumerate(commands):
            btn = QPushButton(label)
            btn.setMinimumHeight(28)
            btn.setFont(QFont("B612 Mono", 9, QFont.Weight.DemiBold))
            btn.clicked.connect(lambda _, p=payload: self._bridge.send(p))
            grid.addWidget(btn, i // cols, i % cols)
        grid.setRowStretch((len(commands) + cols - 1) // cols, 1)
        return page


def create_control_strip(parent: Optional[QWidget] = None) -> tuple[QWidget, CommandBridge]:
    bridge = CommandBridge()
    return ControlStripPanel(bridge, parent), bridge
