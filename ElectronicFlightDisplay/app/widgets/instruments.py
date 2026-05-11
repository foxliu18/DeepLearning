# -*- coding: utf-8 -*-
"""PyQt6 航空电子主飞行显示风格仪表控件（纯绘制，无 QML）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget


@dataclass
class FlightState:
    pitch: float = 0.0
    roll: float = 0.0
    ias: float = 120.0
    altitude: float = 3500.0
    heading: float = 45.0


class AttitudeIndicator(QWidget):
    """主飞行显示式姿态指引（参考波音玻璃驾驶舱：圆角 ADI、横滚刻度弧、俯仰刻度、洋红 FD、CMD）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._pitch = 0.0
        self._roll = 0.0
        self._fd_pitch = 0.0
        self._fd_roll = 0.0
        self._cmd_on = True
        self.setMinimumSize(180, 160)

    def set_attitude(self, pitch: float, roll: float) -> None:
        self._pitch = pitch
        self._roll = roll
        self.update()

    def set_flight_director(self, fd_pitch: float, fd_roll: float) -> None:
        self._fd_pitch = fd_pitch
        self._fd_roll = fd_roll
        self.update()

    def set_cmd_annunciator(self, on: bool) -> None:
        self._cmd_on = on
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        rx = w / 2 - 6
        ry = h / 2 - 6
        rad = max(10.0, min(rx, ry) * 0.08)
        ppd = max(2.6, min(ry, rx) / 55.0)

        painter.setPen(QPen(QColor(20, 22, 24), 2))
        painter.setBrush(QColor(8, 8, 10))
        painter.drawRoundedRect(QRectF(2, 2, w - 4, h - 4), rad + 2, rad + 2)

        clip = QPainterPath()
        clip.addRoundedRect(QRectF(cx - rx, cy - ry, 2 * rx, 2 * ry), rad, rad)
        painter.setClipPath(clip)

        painter.translate(cx, cy)
        painter.rotate(-self._roll)
        painter.translate(0, self._pitch * ppd)

        sky = QColor(0x1a, 0x6f, 0xd8)
        ground = QColor(0x6b, 0x44, 0x22)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(sky)
        painter.drawRect(QRectF(-rx * 2, -ry * 3, rx * 4, ry * 3))
        painter.setBrush(ground)
        painter.drawRect(QRectF(-rx * 2, 0, rx * 4, ry * 3))

        pen = QPen(QColor(255, 255, 255), 3)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(-rx * 2, 0), QPointF(rx * 2, 0))

        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        for deg in range(-40, 41, 10):
            if deg == 0:
                continue
            y = -deg * ppd
            major = abs(deg) % 10 == 0
            lw = 36 if major else 22
            painter.drawLine(QPointF(-lw, y), QPointF(lw, y))
            if major:
                painter.drawText(QRectF(lw + 2, y - 9, 28, 18), Qt.AlignmentFlag.AlignLeft, f"{abs(deg)}")

        # 横滚刻度弧（随姿态球旋转）
        R_arc = min(rx, ry) * 0.92
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.drawArc(QRectF(-R_arc, -R_arc, 2 * R_arc, 2 * R_arc), 30 * 16, 120 * 16)
        painter.setPen(QPen(QColor(255, 255, 255), 1.4))
        for bank in (-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60):
            br = math.radians(bank)
            x0 = math.sin(br) * R_arc
            y0 = -math.cos(br) * R_arc
            x1 = math.sin(br) * (R_arc - 10 if bank % 30 == 0 else R_arc - 6)
            y1 = -math.cos(br) * (R_arc - 10 if bank % 30 == 0 else R_arc - 6)
            painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))

        painter.resetTransform()

        painter.setClipping(False)

        if self._cmd_on:
            painter.setPen(QColor(0x50, 0xd0, 0x60))
            painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
            painter.drawText(QRectF(0, cy - ry + 4, w, 18), Qt.AlignmentFlag.AlignHCenter, "CMD")

        # 飞行指引（洋红十字，机体坐标系下简化偏置）
        painter.translate(cx, cy)
        painter.rotate(-self._roll)
        painter.translate(self._fd_roll * ppd * 0.35, self._fd_pitch * ppd * 0.35)
        painter.setPen(QPen(QColor(0xe8, 0x40, 0xc8), 2))
        L = min(rx, ry) * 0.42
        painter.drawLine(QPointF(-L, 0), QPointF(L, 0))
        painter.drawLine(QPointF(0, -L * 0.55), QPointF(0, L * 0.55))
        painter.drawEllipse(QPointF(0, 0), 4, 4)
        painter.resetTransform()

        # 本机符号（黑白 W 形）
        painter.setPen(QPen(QColor(0, 0, 0), 3))
        painter.setBrush(QColor(250, 250, 250))
        wing = min(rx, ry) * 0.52
        nose = min(rx, ry) * 0.11
        body = QPainterPath()
        body.moveTo(cx, cy - nose * 1.1)
        body.lineTo(cx + wing * 0.95, cy + nose * 1.2)
        body.lineTo(cx + nose * 0.9, cy + nose * 0.55)
        body.lineTo(cx, cy + nose * 0.35)
        body.lineTo(cx - nose * 0.9, cy + nose * 0.55)
        body.lineTo(cx - wing * 0.95, cy + nose * 1.2)
        body.closeSubpath()
        painter.drawPath(body)

        painter.setPen(QPen(QColor(58, 62, 70), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(cx - rx, cy - ry, 2 * rx, 2 * ry), rad, rad)


class VerticalTape(QWidget):
    """垂直刻度带：generic 或波音式灰色带 + 黑白读数窗（可选马赫 / 预选高度 / VSI 条）。"""

    def __init__(self, label: str, unit: str, profile: str = "generic", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._label = label
        self._unit = unit
        self._profile = profile
        self._value = 0.0
        self._major = 10.0
        self._min_v = 40.0
        self._max_v = 300.0
        self._target_alt = 31000.0
        self._vsi_fpm = 0.0
        self._vmax_kt = 340.0
        if profile == "boeing_alt":
            self.setFixedWidth(94)
        elif profile == "boeing_ias":
            self.setFixedWidth(78)
        else:
            self.setFixedWidth(72)
        self.setMinimumHeight(130)

    def configure(self, major: float, min_v: float, max_v: float) -> None:
        self._major = major
        self._min_v = min_v
        self._max_v = max_v

    def set_target_altitude(self, ft: float) -> None:
        self._target_alt = ft
        self.update()

    def set_vsi_fpm(self, fpm: float) -> None:
        self._vsi_fpm = fpm
        self.update()

    def set_value(self, v: float) -> None:
        v = max(self._min_v, min(self._max_v, v))
        if abs(v - self._value) > 1e-3:
            self._value = v
            self.update()

    def _mach_demo(self) -> float:
        return max(0.0, min(0.92, (self._value - 40.0) / 520.0))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        if self._profile.startswith("boeing"):
            self._paint_boeing(painter, w, h)
            return

        grad = QLinearGradient(0, 0, w, 0)
        grad.setColorAt(0, QColor(18, 20, 26))
        grad.setColorAt(1, QColor(35, 38, 48))
        painter.fillRect(self.rect(), grad)

        painter.setPen(QPen(QColor(70, 75, 90), 1))
        painter.drawRect(0, 0, w - 1, h - 1)

        cx = w / 2
        px_per_unit = 4.0
        center_y = h / 2

        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor(200, 205, 220))

        lo = self._value - (center_y / px_per_unit)
        hi = self._value + ((h - center_y) / px_per_unit)
        step = self._major
        start = int(lo / step) * step
        y = start
        while y <= hi + step:
            dy = (self._value - y) * px_per_unit + center_y
            if 24 < dy < h - 28:
                painter.drawLine(QPointF(6, dy), QPointF(w - 6, dy))
                txt = f"{int(y)}" if abs(y) >= 100 else f"{y:.0f}"
                painter.drawText(QRectF(0, dy - 10, w - 4, 20), Qt.AlignmentFlag.AlignRight, txt)
            y += step

        painter.setPen(QPen(QColor(255, 215, 0), 2))
        path = QPainterPath()
        path.moveTo(4, center_y)
        path.lineTo(w - 4, center_y - 8)
        path.lineTo(w - 4, center_y + 8)
        path.closeSubpath()
        painter.setBrush(QColor(255, 215, 0, 60))
        painter.drawPath(path)

        painter.setPen(QColor(240, 245, 255))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.drawText(QRectF(0, 4, w, 16), Qt.AlignmentFlag.AlignHCenter, self._label)
        painter.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        painter.drawText(
            QRectF(0, center_y - 14, w, 28),
            Qt.AlignmentFlag.AlignHCenter,
            f"{self._value:.0f}",
        )
        painter.setFont(QFont("Segoe UI", 7))
        painter.drawText(QRectF(0, h - 18, w, 14), Qt.AlignmentFlag.AlignHCenter, self._unit)

    def _paint_boeing(self, painter: QPainter, w: int, h: int) -> None:
        vsi_w = 18 if self._profile == "boeing_alt" else 0
        tw = w - vsi_w
        painter.fillRect(0, 0, tw, h, QColor(34, 36, 40))
        if vsi_w:
            painter.fillRect(tw, 0, vsi_w, h, QColor(20, 22, 24))
            painter.setPen(QPen(QColor(55, 58, 64), 1))
            painter.drawLine(tw, 0, tw, h)

        cx = tw / 2
        px_per_unit = 3.35 if self._profile == "boeing_alt" else 3.45
        center_y = h / 2

        if self._profile == "boeing_ias" and self._value > self._vmax_kt - 35:
            x0 = tw - 10
            painter.setPen(QPen(QColor(200, 40, 40), 2))
            for yy in range(28, h - 18, 8):
                painter.drawLine(QPointF(x0, yy), QPointF(tw - 2, yy + 4))

        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        if self._profile == "boeing_ias":
            painter.setPen(QColor(0xe8, 0x50, 0xd0))
            mach = self._mach_demo()
            painter.drawText(QRectF(2, 3, tw - 4, 14), Qt.AlignmentFlag.AlignHCenter, f"{mach:.2f}")
        elif self._profile == "boeing_alt":
            painter.setPen(QColor(0xe8, 0x50, 0xd0))
            painter.drawText(
                QRectF(2, 3, tw - 4, 14),
                Qt.AlignmentFlag.AlignHCenter,
                f"{int(round(self._target_alt / 100.0)) * 100:5d}",
            )

        painter.setPen(QColor(230, 232, 238))
        painter.setFont(QFont("Segoe UI", 8))
        lo = self._value - (center_y / px_per_unit)
        hi = self._value + ((h - center_y) / px_per_unit)
        step = self._major
        start = int(lo / step) * step
        y = start
        while y <= hi + step:
            dy = (self._value - y) * px_per_unit + center_y
            if 22 < dy < h - 26:
                painter.drawLine(QPointF(5, dy), QPointF(tw - 5, dy))
                txt = f"{int(y)}" if abs(y) >= 100 else f"{y:.0f}"
                painter.drawText(QRectF(2, dy - 9, tw - 8, 18), Qt.AlignmentFlag.AlignRight, txt)
            y += step

        bw, bh = 58, 30
        painter.setPen(QPen(QColor(255, 255, 255), 1))
        painter.setBrush(QColor(0, 0, 0))
        painter.drawRoundedRect(QRectF(cx - bw / 2, center_y - bh / 2, bw, bh), 3, 3)
        painter.setPen(QColor(255, 255, 255))
        painter.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        if self._profile == "boeing_alt":
            painter.drawText(QRectF(cx - bw / 2, center_y - bh / 2, bw, bh), Qt.AlignmentFlag.AlignCenter, f"{int(self._value):,}".replace(",", ""))
        else:
            painter.drawText(QRectF(cx - bw / 2, center_y - bh / 2, bw, bh), Qt.AlignmentFlag.AlignCenter, f"{int(self._value)}")

        painter.setPen(QColor(160, 165, 175))
        painter.setFont(QFont("Segoe UI", 7))
        painter.drawText(QRectF(0, h - 16, tw, 12), Qt.AlignmentFlag.AlignHCenter, self._label)

        if self._profile == "boeing_alt":
            painter.setPen(QColor(0x50, 0xd0, 0x68))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            painter.drawText(QRectF(0, h - 30, tw, 14), Qt.AlignmentFlag.AlignHCenter, "STD")
            self._paint_vsi(painter, tw, w, h, center_y)

    def _paint_vsi(self, painter: QPainter, tw: int, w: int, h: int, center_y: float) -> None:
        x0 = tw + 3
        x1 = w - 3
        mid = center_y
        painter.setPen(QColor(90, 95, 105))
        for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
            yy = mid - frac * (h * 0.22)
            painter.drawLine(QPointF(x0, yy), QPointF(x1, yy))
        mx = 2200.0
        t = max(-1.0, min(1.0, self._vsi_fpm / mx))
        yy = mid - t * (h * 0.22)
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.drawLine(QPointF((x0 + x1) / 2 - 6, yy), QPointF((x0 + x1) / 2 + 6, yy))


class HeadingTape(QWidget):
    """底部航向带；可选波音式 MAG 标注 + 洋红预选航向游标。高度由父级分配（便于加粗刻度）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._heading = 0.0
        self._selected_heading = 0.0
        self._boeing = False
        self.setMinimumHeight(40)
        self.setMaximumHeight(200)
        self.setMinimumWidth(200)

    def set_heading(self, deg: float) -> None:
        self._heading = deg % 360.0
        self.update()

    def set_selected_heading(self, deg: float) -> None:
        self._selected_heading = deg % 360.0
        self.update()

    def set_boeing_style(self, on: bool) -> None:
        self._boeing = on
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        bg = QColor(8, 9, 11) if self._boeing else QColor(22, 24, 30)
        painter.fillRect(self.rect(), bg)

        painter.setPen(QPen(QColor(45, 50, 58), 1))
        painter.drawLine(0, 0, w, 0)

        cx = w / 2
        scale = max(1.0, h / 40.0)
        px_per_deg = (3.05 if self._boeing else 3.2) * min(1.35, scale * 0.55 + 0.72)
        center_y = h * (0.50 if h >= 56 else 0.55)
        hdg = self._heading
        deg_span = w / px_per_deg + 20
        d0 = int(-deg_span // 5) * 5
        d1 = int(deg_span // 5) * 5 + 5

        if self._boeing:
            arc_top = max(4.0, h * 0.12)
            arc_h = max(h * 0.55, h - arc_top - 8)
            arc_rect = QRectF(18.0, arc_top, float(w - 36), float(arc_h))
            painter.setPen(QPen(QColor(230, 232, 238), max(1.5, h / 28.0)))
            painter.drawArc(arc_rect, 35 * 16, 110 * 16)

        fs = max(8, min(13, int(h * 0.20)))
        painter.setFont(QFont("Segoe UI", fs))
        painter.setPen(QColor(180, 185, 200))

        for delta in range(d0, d1 + 1, 5):
            x = cx + delta * px_per_deg
            if x < -12 or x > w + 12:
                continue
            h_at = hdg + delta
            major = int(round(h_at)) % 360
            if major < 0:
                major += 360
            tick_maj = max(10.0, h * 0.22)
            tick_min = max(5.0, h * 0.12)
            if major % 10 == 0:
                painter.setPen(QColor(220, 224, 235))
                painter.drawLine(QPointF(x, center_y - tick_maj), QPointF(x, center_y))
                painter.drawText(
                    QRectF(x - 22, 2, 44, max(14.0, h * 0.28)),
                    Qt.AlignmentFlag.AlignHCenter,
                    f"{major:03d}",
                )
            else:
                painter.setPen(QColor(120, 125, 138))
                painter.drawLine(QPointF(x, center_y - tick_min), QPointF(x, center_y))

        if self._boeing:
            dh = ((self._selected_heading - hdg + 540.0) % 360.0) - 180.0
            sx = cx + dh * px_per_deg
            if 8 < sx < w - 8:
                painter.setPen(QPen(QColor(0xe8, 0x50, 0xd0), 2))
                painter.setBrush(QColor(0xe8, 0x50, 0xd0))
                tri = QPainterPath()
                tri_h = max(12.0, h * 0.28)
                tri.moveTo(sx, center_y - tri_h)
                tri.lineTo(sx - 7, center_y - 4)
                tri.lineTo(sx + 7, center_y - 4)
                tri.closeSubpath()
                painter.drawPath(tri)
            painter.setPen(QColor(0x50, 0xd0, 0x68))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(8, h - 6, "MAG")

        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.setBrush(QColor(255, 255, 255))
        tri = QPainterPath()
        tri.moveTo(cx, 2)
        tri.lineTo(cx - 8, 16)
        tri.lineTo(cx + 8, 16)
        tri.closeSubpath()
        painter.drawPath(tri)

        painter.setPen(QColor(255, 255, 255))
        bf = max(10, min(16, int(h * 0.28)))
        painter.setFont(QFont("Segoe UI", bf, QFont.Weight.Bold))
        painter.drawText(
            QRectF(cx - 50, h - max(18.0, h * 0.38), 100, max(16.0, h * 0.32)),
            Qt.AlignmentFlag.AlignHCenter,
            f"{int(hdg):03d}",
        )


class NavigationDisplay(QWidget):
    """导航显示（ND）：北向上距离环、罗盘、洋红色航路与航路点。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._heading = 0.0
        self._range_nm = 80.0
        # 航路点方位（相对正北，度）与归一化距离（0~1 在最外环内）
        self._waypoints: tuple[tuple[float, float, str], ...] = (
            (28.0, 0.42, "WPT1"),
            (52.0, 0.68, "WPT2"),
            (118.0, 0.55, "WPT3"),
        )
        self.setMinimumSize(240, 220)

    def set_heading(self, deg: float) -> None:
        self._heading = deg % 360.0
        self.update()

    def set_range_nm(self, nm: float) -> None:
        self._range_nm = max(5.0, nm)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        r = min(w, h) / 2 - 28

        bg = QLinearGradient(0, 0, w, h)
        bg.setColorAt(0, QColor(8, 22, 18))
        bg.setColorAt(1, QColor(4, 12, 10))
        painter.fillRect(self.rect(), bg)

        painter.setPen(QPen(QColor(45, 95, 75), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for frac in (1 / 3, 2 / 3, 1.0):
            painter.drawEllipse(QPointF(cx, cy), r * frac, r * frac)

        # 径向方位线
        painter.setPen(QPen(QColor(40, 80, 62), 1, Qt.PenStyle.DotLine))
        for deg in range(0, 360, 30):
            rad = math.radians(deg)
            painter.drawLine(
                QPointF(cx, cy),
                QPointF(cx + r * math.sin(rad), cy - r * math.cos(rad)),
            )

        # 外圈罗盘刻度与标签
        painter.setPen(QColor(160, 200, 175))
        painter.setFont(QFont("Segoe UI", 8))
        labels = {0: "N", 30: "3", 60: "6", 90: "E", 120: "12", 150: "15", 180: "S", 210: "21", 240: "24", 270: "W", 300: "30", 330: "33"}
        for deg in range(0, 360, 30):
            rad = math.radians(deg)
            x1 = cx + (r - 4) * math.sin(rad)
            y1 = cy - (r - 4) * math.cos(rad)
            x0 = cx + (r - 14) * math.sin(rad)
            y0 = cy - (r - 14) * math.cos(rad)
            painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))
            lab = labels.get(deg, str(deg // 10))
            tx = cx + (r - 22) * math.sin(rad) - 10
            ty = cy - (r - 22) * math.cos(rad) - 8
            painter.drawText(QRectF(tx, ty, 20, 16), Qt.AlignmentFlag.AlignCenter, lab)

        # 航路（地理坐标）
        pts: list[QPointF] = []
        for brg, dist_f, _ in self._waypoints:
            rad = math.radians(brg)
            d = r * dist_f
            pts.append(QPointF(cx + d * math.sin(rad), cy - d * math.cos(rad)))

        painter.setPen(QPen(QColor(220, 80, 200), 2, Qt.PenStyle.DashLine))
        for i in range(len(pts) - 1):
            painter.drawLine(pts[i], pts[i + 1])
        painter.setPen(QPen(QColor(255, 120, 230), 1))
        painter.setBrush(QColor(220, 80, 200, 90))
        for p, (_, __, name) in zip(pts, self._waypoints):
            d = 7
            dia = QPainterPath()
            dia.moveTo(p.x(), p.y() - d)
            dia.lineTo(p.x() + d, p.y())
            dia.lineTo(p.x(), p.y() + d)
            dia.lineTo(p.x() - d, p.y())
            dia.closeSubpath()
            painter.drawPath(dia)
            painter.setPen(QColor(230, 240, 235))
            painter.drawText(QRectF(p.x() + 10, p.y() - 18, 48, 14), name)
            painter.setPen(QPen(QColor(255, 120, 230), 1))

        # 本机符号（北向上：机头指向当前航向）
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(self._heading)
        painter.setPen(QPen(QColor(255, 215, 0), 2))
        painter.setBrush(QColor(255, 215, 0, 70))
        ac = QPainterPath()
        ac.moveTo(0, -14)
        ac.lineTo(12, 14)
        ac.lineTo(0, 8)
        ac.lineTo(-12, 14)
        ac.closeSubpath()
        painter.drawPath(ac)
        painter.restore()

        # 边框与状态栏区域
        painter.setPen(QPen(QColor(55, 120, 90), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(2, 2, w - 4, h - 4, 4, 4)

        painter.setPen(QColor(140, 175, 155))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.drawText(10, 18, f"RNG {self._range_nm:.0f} NM")
        painter.drawText(w - 120, 18, f"HDG {int(self._heading):03d}°")
        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor(100, 140, 120))
        painter.drawText(10, h - 10, "N-UP  ARC  模拟航路")


class VerticalSituationDisplay(QWidget):
    """纵向高度剖面（VSD）：距离轴 + 高度轴、地形、计划/预测剖面、飞机位置。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._alt_ft = 3500.0
        self._hdg = 45.0
        self._scroll = 0.0
        self.setMinimumHeight(72)

    def set_profile(self, alt_ft: float, heading: float) -> None:
        self._alt_ft = max(0.0, alt_ft)
        self._hdg = heading % 360.0
        self._scroll = (self._scroll + 0.4) % 1000.0
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(self.rect(), QColor(0, 0, 0))

        lm, bm, rm = 34, 22, 8
        plot = QRectF(lm, 6, float(w - lm - rm), float(h - bm - 8))
        painter.setPen(QPen(QColor(70, 75, 82), 1))
        painter.drawRect(plot)

        alt_max = 10000.0
        dist_max = 40.0

        def y_alt(ft: float) -> float:
            t = max(0.0, min(1.0, ft / alt_max))
            return plot.bottom() - t * plot.height()

        def x_dist(nm: float) -> float:
            t = max(0.0, min(1.0, nm / dist_max))
            return plot.left() + t * plot.width()

        painter.setPen(QColor(140, 145, 155))
        painter.setFont(QFont("Segoe UI", 8))
        for lab, ft in ((0, 0.0), (4000, 4000.0), (8000, 8000.0)):
            yy = y_alt(ft)
            painter.drawLine(QPointF(plot.left() - 4, yy), QPointF(plot.left(), yy))
            painter.drawText(QRectF(2, yy - 8, lm - 8, 16), Qt.AlignmentFlag.AlignRight, str(lab))

        painter.setPen(QColor(120, 125, 135))
        for lab, nm in ((0, 0.0), (10, 10.0), (20, 20.0)):
            xx = x_dist(nm)
            painter.drawLine(QPointF(xx, plot.bottom()), QPointF(xx, plot.bottom() + 4))
            painter.drawText(QRectF(xx - 12, plot.bottom() + 6, 28, 14), Qt.AlignmentFlag.AlignHCenter, str(lab))

        # 地形（绿色折线）
        terrain: list[QPointF] = []
        step = max(4, int(plot.width() / 40))
        for i in range(0, int(plot.width()) + 1, step):
            xx = plot.left() + i
            u = (i + self._scroll) * 0.08
            terr_ft = 400.0 + 2200.0 * (0.5 + 0.5 * math.sin(u)) + 400.0 * math.sin(u * 2.3)
            yy = y_alt(terr_ft)
            yy = min(plot.bottom() - 2, max(plot.top() + plot.height() * 0.55, yy))
            terrain.append(QPointF(xx, yy))
        painter.setPen(QPen(QColor(0x40, 0xc8, 0x58), 2))
        for i in range(len(terrain) - 1):
            painter.drawLine(terrain[i], terrain[i + 1])

        # 洋红计划剖面（虚线）
        pen_m = QPen(QColor(0xe8, 0x40, 0xc8), 2, Qt.PenStyle.DashLine)
        painter.setPen(pen_m)
        p0 = QPointF(x_dist(2), y_alt(1800))
        p1 = QPointF(x_dist(32), y_alt(8200))
        painter.drawLine(p0, p1)

        # 青色预测/趋势段
        pen_c = QPen(QColor(0x40, 0xd8, 0xe8), 1.5, Qt.PenStyle.DashLine)
        painter.setPen(pen_c)
        q0 = QPointF(x_dist(18), y_alt(6500))
        q1 = QPointF(x_dist(36), y_alt(4200))
        painter.drawLine(q0, q1)

        # 航路点符号（简化为 V 形）
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        for px, py in ((q0.x(), q0.y()), (q1.x(), q1.y())):
            painter.drawLine(QPointF(px - 4, py + 3), QPointF(px, py - 4))
            painter.drawLine(QPointF(px, py - 4), QPointF(px + 4, py + 3))
        painter.setPen(QPen(QColor(0xf0, 0xd8, 0x40), 2))
        mx = (q0.x() + q1.x()) * 0.5
        my = (q0.y() + q1.y()) * 0.5
        painter.drawLine(QPointF(mx - 4, my + 3), QPointF(mx, my - 4))
        painter.drawLine(QPointF(mx, my - 4), QPointF(mx + 4, my + 3))

        # 参考高度线 + 飞机（绿点）
        ac_nm = 12.0 + 6.0 * math.sin(self._hdg * 0.05)
        ac_x = x_dist(ac_nm)
        ref_y = y_alt(self._alt_ft)
        painter.setPen(QPen(QColor(255, 255, 255), 1.5))
        painter.drawLine(QPointF(plot.left(), ref_y), QPointF(plot.right(), ref_y))
        painter.setBrush(QColor(0x40, 0xe8, 0x60))
        painter.setPen(QPen(QColor(0x90, 0xff, 0xa0), 1))
        painter.drawEllipse(QPointF(ac_x, ref_y), 5, 5)

        painter.setPen(QColor(120, 170, 140))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.drawText(plot.left(), 16, "VSD / 纵向剖面")

        painter.setPen(QPen(QColor(55, 120, 90), 1))
        painter.drawRoundedRect(1, 1, w - 2, h - 2, 2, 2)


class SlipSkidBall(QWidget):
    """简易侧滑球（装饰 + 轻微绑定横滚变化）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._offset = 0.0
        self.setFixedSize(96, 30)

    def set_slip(self, offset: float) -> None:
        self._offset = max(-1.0, min(1.0, offset))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        painter.setBrush(QColor(30, 32, 40))
        painter.setPen(QPen(QColor(70, 75, 90), 1))
        painter.drawRoundedRect(2, 2, w - 4, h - 4, 6, 6)

        cx = w / 2 + self._offset * (w / 2 - 18)
        cy = h / 2
        painter.setBrush(QColor(220, 225, 235))
        painter.setPen(QPen(QColor(100, 105, 120), 1))
        painter.drawEllipse(QPointF(cx, cy), 10, 10)

        painter.setPen(QPen(QColor(255, 215, 0), 1))
        painter.drawLine(QPointF(w / 2, 4), QPointF(w / 2, h - 4))
