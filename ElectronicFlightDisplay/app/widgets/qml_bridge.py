# -*- coding: utf-8 -*-
"""QML 与 Python 之间的指令桥接（供 ControlStrip.qml 调用）。"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot


class CommandBridge(QObject):
    """由 QML 调用 send(cmd)，转发为 Qt 信号供主窗口连接。"""

    command_sent = Signal(str)

    @Slot(str)
    def send(self, cmd: str) -> None:
        self.command_sent.emit(cmd)
