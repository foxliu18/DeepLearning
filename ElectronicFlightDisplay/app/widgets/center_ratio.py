# -*- coding: utf-8 -*-
"""中间列垂直比例：上 3/4、下 1/4。"""

from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import QVBoxLayout, QWidget


class CenterRatioColumn(QWidget):
    """上部固定为可用高度的 3/4，下部 1/4。"""

    def __init__(self, top: QWidget, bottom: QWidget, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._top = top
        self._bottom = bottom
        self._vlay = QVBoxLayout(self)
        self._vlay.setContentsMargins(2, 0, 2, 2)
        self._vlay.setSpacing(4)
        self._vlay.addWidget(top)
        self._vlay.addWidget(bottom)

    def _sync_heights(self) -> None:
        """按当前总高度切分：上 75% 给 PFD+ND，下 25% 给快捷控制条（最小总高 160 防除零）。"""
        m = self._vlay.contentsMargins()
        sp = self._vlay.spacing()
        avail = self.height() - m.top() - m.bottom() - sp
        avail = max(160, avail)
        th = int(avail * 3 / 4)
        bh = avail - th
        self._top.setFixedHeight(th)
        self._bottom.setFixedHeight(bh)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_heights()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_heights()
