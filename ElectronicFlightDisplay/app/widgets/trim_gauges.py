# -*- coding: utf-8 -*-
"""TRIMS 风格控制面仪表：纵向角度、弧向襟翼、双发油门。"""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGridLayout, QSizePolicy, QWidget

_TRIM_BG = QColor(0x3A, 0x3A, 0x3A)
_TRIM_LINE = QColor(0xE8, 0xE8, 0xE8)
_TRIM_LABEL = QColor(0xF0, 0xF0, 0xF0)
_TRIM_POINTER = QColor(0x58, 0xC8, 0xE8)
_TRIM_MARKER = QColor(0x48, 0xD8, 0x58)

_AIL_DEG_SPAN = 25.0


def _mono_font(pt: int, bold: bool = False) -> QFont:
    f = QFont("Consolas", pt)
    if bold:
        f.setWeight(QFont.Weight.Bold)
    f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return f


class VerticalTrimGauge(QWidget):
    """纵向刻度：右缘竖线 + 左侧青色水平指针（升降舵 / 副翼 / 油门）。"""

    def __init__(
        self,
        title: str,
        top_label: str,
        bottom_label: str,
        *,
        show_trim: bool = True,
        show_angle_text: bool = False,
        angle_span_deg: float = 25.0,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._title = title
        self._top = top_label
        self._bottom = bottom_label
        self._show_trim = show_trim
        self._show_angle = show_angle_text
        self._angle_span = angle_span_deg
        self._value = 0.0
        self._trim = 0.0
        self.setMinimumSize(64, 80)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_value(self, v: float) -> None:
        v = max(-1.0, min(1.0, float(v)))
        if abs(v - self._value) > 1e-4:
            self._value = v
            self.update()

    def set_trim(self, v: float) -> None:
        v = max(-1.0, min(1.0, float(v)))
        if abs(v - self._trim) > 1e-4:
            self._trim = v
            self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), _TRIM_BG)

        p.setPen(_TRIM_LABEL)
        p.setFont(_mono_font(8, True))
        p.drawText(QRectF(0, 2, w, 13), Qt.AlignmentFlag.AlignHCenter, self._title)

        top_y, bot_y = 18.0, h - (22.0 if self._show_angle else 14.0)
        rail_x = w * 0.72
        span = bot_y - top_y

        p.setPen(QPen(_TRIM_LINE, 2))
        p.drawLine(QPointF(rail_x, top_y), QPointF(rail_x, bot_y))
        tick = 6.0
        p.drawLine(QPointF(rail_x - tick, top_y), QPointF(rail_x + tick, top_y))
        p.drawLine(QPointF(rail_x - tick, bot_y), QPointF(rail_x + tick, bot_y))

        p.setFont(_mono_font(7, True))
        p.drawText(QRectF(rail_x + 4, top_y - 6, 34, 12), Qt.AlignmentFlag.AlignLeft, self._top)
        p.drawText(QRectF(rail_x + 4, bot_y - 6, 34, 12), Qt.AlignmentFlag.AlignLeft, self._bottom)

        def y_for(t: float) -> float:
            return top_y + (1.0 - (t + 1.0) * 0.5) * span

        if self._show_trim:
            ty = y_for(self._trim)
            p.fillRect(QRectF(rail_x - 2, ty - 4, 4, 8), _TRIM_MARKER)

        vy = y_for(self._value)
        self._draw_h_pointer(p, rail_x - 12, vy, rail_x - 3)

        if self._show_angle:
            deg = self._value * self._angle_span
            p.setPen(_TRIM_LABEL)
            p.setFont(_mono_font(8, True))
            p.drawText(
                QRectF(0, h - 16, w, 14),
                Qt.AlignmentFlag.AlignHCenter,
                f"{deg:+.0f}°",
            )

    @staticmethod
    def _draw_h_pointer(p: QPainter, tip_x: float, cy: float, base_x: float) -> None:
        path = QPainterPath()
        path.moveTo(tip_x, cy)
        path.lineTo(base_x, cy - 3.5)
        path.lineTo(base_x, cy + 3.5)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_TRIM_POINTER)
        p.drawPath(path)


class HorizontalTrimGauge(QWidget):
    """横向刻度（方向舵）。"""

    def __init__(
        self,
        title: str,
        left_label: str,
        right_label: str,
        *,
        show_trim: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._title = title
        self._left = left_label
        self._right = right_label
        self._show_trim = show_trim
        self._value = 0.0
        self._trim = 0.0
        self.setMinimumSize(80, 48)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_value(self, v: float) -> None:
        v = max(-1.0, min(1.0, float(v)))
        if abs(v - self._value) > 1e-4:
            self._value = v
            self.update()

    def set_trim(self, v: float) -> None:
        v = max(-1.0, min(1.0, float(v)))
        if abs(v - self._trim) > 1e-4:
            self._trim = v
            self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), _TRIM_BG)

        p.setPen(_TRIM_LABEL)
        p.setFont(_mono_font(8, True))
        p.drawText(QRectF(0, 2, w, 13), Qt.AlignmentFlag.AlignHCenter, self._title)

        margin_x = 14.0
        x0, x1 = margin_x, w - margin_x
        mid_y = h * 0.58
        span = x1 - x0
        tick_h = 7.0

        p.setPen(QPen(_TRIM_LINE, 2))
        p.drawLine(QPointF(x0, mid_y), QPointF(x1, mid_y))
        p.drawLine(QPointF(x0, mid_y), QPointF(x0, mid_y + tick_h))
        p.drawLine(QPointF(x1, mid_y), QPointF(x1, mid_y + tick_h))

        p.setFont(_mono_font(7, True))
        p.drawText(QRectF(x0 - 2, mid_y + 9, 24, 12), Qt.AlignmentFlag.AlignLeft, self._left)
        p.drawText(QRectF(x1 - 22, mid_y + 9, 24, 12), Qt.AlignmentFlag.AlignRight, self._right)

        def x_for(t: float) -> float:
            return x0 + (t + 1.0) * 0.5 * span

        if self._show_trim:
            tx = x_for(self._trim)
            p.fillRect(QRectF(tx - 3, mid_y - 2, 6, 4), _TRIM_MARKER)

        vx = x_for(self._value)
        path = QPainterPath()
        path.moveTo(vx, mid_y - 12)
        path.lineTo(vx - 3.5, mid_y - 1)
        path.lineTo(vx + 3.5, mid_y - 1)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_TRIM_POINTER)
        p.drawPath(path)


class ArcFlapGauge(QWidget):
    """襟翼：枢轴固定，指针仅向下偏转 0° / 15° / 25°。"""

    _FLAP_DEG = (0.0, 20.0, 90.0)
    _POS_LABELS = ("0°", "15°", "25°")

    def __init__(self, title: str, *, hinge_left: bool = True, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._title = title
        self._hinge_left = hinge_left
        self._index = 0.0  # 0→0°, 1→15°, 2→25°
        self.setMinimumSize(72, 64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_position(self, index: float) -> None:
        index = max(0.0, min(2.0, float(index)))
        if abs(index - self._index) > 1e-4:
            self._index = index
            self.update()

    def _deflection_deg(self) -> float:
        """当前偏转角（度，仅向下，0~25）。"""
        idx = self._index
        d0, d1, d2 = self._FLAP_DEG
        if idx <= 1.0:
            return d0 + (d1 - d0) * idx
        return d1 + (d2 - d1) * (idx - 1.0)

    def _layout(self, w: float, h: float) -> tuple[float, float, float, float, float, float]:
        """按绘图区宽高约束求最大等比半径，尽量填满 frame。"""
        title_h = 14.0
        margin_s = 5.0
        margin_b = 5.0
        label_w = 32.0
        plot_top = title_h + 3.0
        plot_bottom = h - margin_b
        plot_h = max(32.0, plot_bottom - plot_top)
        plot_w = max(32.0, w - 2 * margin_s)
        sin_max = math.sin(math.radians(self._FLAP_DEG[-1]))

        if self._hinge_left:
            px = margin_s
            r_by_w = plot_w - label_w - margin_s
        else:
            px = w - margin_s
            r_by_w = plot_w - label_w - margin_s

        py = plot_top + 2.0
        r_by_h = (plot_bottom - py - 4.0) / max(sin_max, 0.01)
        radius = max(20.0, min(r_by_w, r_by_h))
        scale = radius / 70.0
        return px, py, radius, plot_top, plot_bottom, scale

    def _pivot_and_radius(self, w: float, h: float) -> tuple[float, float, float]:
        px, py, radius, _, _, _ = self._layout(w, h)
        return px, py, radius

    def _tip_for_deg(self, px: float, py: float, R: float, deg: float) -> QPointF:
        """水平 0° 为翼面伸出方向，正值仅表示向下偏转。"""
        rad = math.radians(deg)
        if self._hinge_left:
            return QPointF(px + R * math.cos(rad), py + R * math.sin(rad))
        return QPointF(px - R * math.cos(rad), py + R * math.sin(rad))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), _TRIM_BG)

        p.setPen(_TRIM_LABEL)
        p.setFont(_mono_font(8, True))
        p.drawText(QRectF(0, 2, w, 13), Qt.AlignmentFlag.AlignHCenter, self._title)

        px, py, R, plot_top, plot_bottom, sc = self._layout(w, h)
        d_min, d_max = self._FLAP_DEG[0], self._FLAP_DEG[-1]
        lw = max(1.5, 2.0 * sc)
        pivot_r = max(3.0, 3.5 * sc)
        head_len = max(7.0, 10.0 * sc)
        head_w = max(3.0, 4.0 * sc)
        lbl_pt = max(7, min(10, int(7 * sc)))

        # 刻度弧：0° → 25°（尽量贴满绘图区）
        p.setPen(QPen(_TRIM_LINE, lw))
        nseg = 24
        arc_path = QPainterPath()
        for i in range(nseg + 1):
            deg = d_min + (d_max - d_min) * (i / nseg)
            q = self._tip_for_deg(px, py, R * 0.98, deg)
            if i == 0:
                arc_path.moveTo(q)
            else:
                arc_path.lineTo(q)
        p.drawPath(arc_path)

        p.setFont(_mono_font(lbl_pt, True))
        for deg, lab in zip(self._FLAP_DEG, self._POS_LABELS):
            tick_in = self._tip_for_deg(px, py, R * 0.78, deg)
            tick_out = self._tip_for_deg(px, py, R * 0.64, deg)
            p.setPen(QPen(_TRIM_LINE, lw))
            p.drawLine(tick_in, tick_out)
            p.setPen(_TRIM_LABEL)
            lx = tick_out.x() + (5 if self._hinge_left else -30)
            ly = max(plot_top, min(tick_out.y() - 6, plot_bottom - lbl_pt - 2))
            p.drawText(QRectF(lx, ly, 30, lbl_pt + 4), Qt.AlignmentFlag.AlignLeft, lab)

        defl = self._deflection_deg()
        tip = self._tip_for_deg(px, py, R * 0.96, defl)
        p.setPen(QPen(_TRIM_LINE, lw))
        p.setBrush(_TRIM_LINE)
        p.drawEllipse(QPointF(px, py), pivot_r, pivot_r)

        p.setPen(QPen(_TRIM_POINTER, max(2.0, 2.5 * sc)))
        p.drawLine(QPointF(px, py), tip)
        head = QPainterPath()
        dx, dy = tip.x() - px, tip.y() - py
        ln = math.hypot(dx, dy) or 1.0
        ux, uy = dx / ln, dy / ln
        pxp, pyp = -uy, ux
        head.moveTo(tip)
        head.lineTo(tip.x() - ux * head_len + pxp * head_w, tip.y() - uy * head_len + pyp * head_w)
        head.lineTo(tip.x() - ux * head_len - pxp * head_w, tip.y() - uy * head_len - pyp * head_w)
        head.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_TRIM_POINTER)
        p.drawPath(head)


class ControlSurfaceGauges(QWidget):
    """左列：升降舵 + 双油门；右区：方向舵、左右副翼、左右襟翼。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._elev = VerticalTrimGauge("ELEV", "DN", "UP", show_trim=True)
        self._rud = HorizontalTrimGauge("RUD", "L", "R", show_trim=True)
        self._ail_l = VerticalTrimGauge(
            "AIL L", "UP", "DN", show_trim=False, show_angle_text=True, angle_span_deg=_AIL_DEG_SPAN
        )
        self._ail_r = VerticalTrimGauge(
            "AIL R", "UP", "DN", show_trim=False, show_angle_text=True, angle_span_deg=_AIL_DEG_SPAN
        )
        self._thr_l = VerticalTrimGauge("THR L", "MAX", "IDLE", show_trim=False)
        self._thr_r = VerticalTrimGauge("THR R", "MAX", "IDLE", show_trim=False)
        self._flap_l = ArcFlapGauge("FLAP L", hinge_left=True)
        self._flap_r = ArcFlapGauge("FLAP R", hinge_left=False)

        grid = QGridLayout(self)
        grid.setContentsMargins(3, 3, 3, 3)
        grid.setSpacing(3)

        # 重新规划为 4 列：左侧(0,1列)，右侧(2,3列)
        # ---------------------------------------------------------
        # 左侧区域：ELEV + THR L/R
        # ELEV 占据 0-2 行，横跨 0-1 两列
        # addWidget(控件, 行, 列, 行跨度, 列跨度)
        grid.addWidget(self._elev, 0, 0, 2, 2)

        # THR L 和 THR R 并排，起始于第 3 行，向下跨 2 行（占据3和4行）
        grid.addWidget(self._thr_l, 2, 0, 3, 1)
        grid.addWidget(self._thr_r, 2, 1, 3, 1)

        # ---------------------------------------------------------
        # 右侧区域：RUD + AIL + FLAP
        # RUD 占据第 0 行，横跨 2-3 两列
        grid.addWidget(self._rud, 0, 2, 1, 2)

        # 副翼 AIL L/R 占据 1-2 行
        grid.addWidget(self._ail_l, 1, 2, 2, 1)
        grid.addWidget(self._ail_r, 1, 3, 2, 1)

        # 襟翼 FLAP L/R 占据 3-4 行，与左侧 THR 齐高
        grid.addWidget(self._flap_l, 3, 2, 2, 1)
        grid.addWidget(self._flap_r, 3, 3, 2, 1)

        # ---------------------------------------------------------
        # 行权重设置 (保持原有的 2+2+2+1+1 比例)
        for row, weight in enumerate((2, 2, 2, 1, 1)):
            grid.setRowStretch(row, weight)

        # 列权重设置
        # 原比例是 左(1) : 右1(2) : 右2(2)
        # 现在左边拆成两份，所以权重设为 0.5, 0.5, 2, 2 -> 扩大两倍得到 1, 1, 4, 4
        grid.setColumnStretch(0, 1)  # THR L 宽度
        grid.setColumnStretch(1, 1)  # THR R 宽度
        grid.setColumnStretch(2, 4)  # 右侧列1
        grid.setColumnStretch(3, 4)  # 右侧列2

    def set_surfaces(
        self,
        *,
        elevator: float,
        elevator_trim: float,
        rudder: float,
        rudder_trim: float,
        aileron_l: float,
        aileron_r: float,
        flaps_l: float,
        flaps_r: float,
        throttle_l: float,
        throttle_r: float,
    ) -> None:
        self._elev.set_value(elevator)
        self._elev.set_trim(elevator_trim)
        self._rud.set_value(rudder)
        self._rud.set_trim(rudder_trim)
        self._ail_l.set_value(aileron_l)
        self._ail_r.set_value(aileron_r)
        self._thr_l.set_value(throttle_l)
        self._thr_r.set_value(throttle_r)
        self._flap_l.set_position(flaps_l)
        self._flap_r.set_position(flaps_r)
