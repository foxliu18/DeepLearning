# -*- coding: utf-8 -*-
"""中间列：上 3/4 PFD|ND，下 1/4 QML 快捷控制条。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtWidgets import QHBoxLayout, QSizePolicy, QWidget

from app.widgets.center_ratio import CenterRatioColumn
from app.widgets.nd_panel import build_nd_panel
from app.widgets.pfd_panel import build_pfd_panel
from app.widgets.qml_bridge import CommandBridge

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def create_control_strip_qml(parent: Optional[QWidget]) -> tuple[QWidget, CommandBridge]:
    """加载 qml/ControlStrip.qml，返回 (QQuickWidget 或回退 QWidget, CommandBridge)。"""
    bridge = CommandBridge()
    try:
        from PyQt6.QtQuickWidgets import QQuickWidget
    except ImportError:
        qw: QWidget = _fallback_control_strip(parent, bridge)
        return qw, bridge

    qw = QQuickWidget(parent)
    qw.setResizeMode(QQuickWidget.ResizeMode.SizeRootObjectToView)  # QML 根随控件拉伸
    qw.engine().rootContext().setContextProperty("commandBridge", bridge)
    qml_path = _PROJECT_ROOT / "qml" / "ControlStrip.qml"
    qw.setSource(QUrl.fromLocalFile(str(qml_path.resolve())))
    if qw.rootObject() is None:
        qw = _fallback_control_strip(parent, bridge)
        return qw, bridge
    qw.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    return qw, bridge


def _fallback_control_strip(parent: Optional[QWidget], bridge: CommandBridge) -> QWidget:
    from PyQt6.QtWidgets import QGridLayout, QLabel, QPushButton

    w = QWidget(parent)
    gl = QGridLayout(w)
    gl.addWidget(QLabel("QML 未加载，使用回退按钮。请安装 PyQt6-QtQuickWidgets"), 0, 0, 1, 4)
    cmds = [
        ("ARM", "CMD ARM"),
        ("RTL", "CMD RTL"),
        ("LAND", "CMD LAND"),
    ]
    for i, (lab, cmd) in enumerate(cmds):
        b = QPushButton(lab)
        b.clicked.connect(lambda checked, c=cmd: bridge.send(c))
        gl.addWidget(b, 1, i)
    return w


def build_center_column(win: Any) -> QWidget:
    """中间列：横向 PFD|ND（同高、等比伸缩），下为 QML 控制条（高度由 CenterRatioColumn 锁 1/4）。"""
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
    h.addWidget(nd, stretch=1)  # 与 PFD 同 stretch，列宽约 1:1

    control_w, bridge = create_control_strip_qml(win)
    win.center_command_bridge = bridge
    return CenterRatioColumn(top, control_w)
