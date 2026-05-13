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
    """与仿真器共享的瞬时飞行状态（度 / 节 / 英尺）。"""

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
        """俯仰/横滚（度）；触发重绘。"""
        self._pitch = pitch
        self._roll = roll
        self.update()

    def set_flight_director(self, fd_pitch: float, fd_roll: float) -> None:
        """飞行指引杆偏置（度，机体坐标简化）。"""
        self._fd_pitch = fd_pitch
        self._fd_roll = fd_roll
        self.update()

    def set_cmd_annunciator(self, on: bool) -> None:
        """是否绘制顶缘 CMD 字样。"""
        self._cmd_on = on
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        rx = w / 2 - 6  # ADI 椭圆半轴（留边距）
        ry = h / 2 - 6
        rad = max(10.0, min(rx, ry) * 0.08)  # 圆角半径
        ppd = max(2.6, min(ry, rx) / 55.0)  # 俯仰刻度：度 → 像素

        # 外框：深灰底 + 粗边（仪表外圈）
        painter.setPen(QPen(QColor(20, 22, 24), 2))
        painter.setBrush(QColor(8, 8, 10))
        painter.drawRoundedRect(QRectF(2, 2, w - 4, h - 4), rad + 2, rad + 2)

        clip = QPainterPath()
        clip.addRoundedRect(QRectF(cx - rx, cy - ry, 2 * rx, 2 * ry), rad, rad)
        painter.setClipPath(clip)

        # 姿态球：先横滚再俯仰平移，再画天地分界线
        painter.translate(cx, cy)
        painter.rotate(-self._roll)
        painter.translate(0, self._pitch * ppd)

        sky = QColor(0x1a, 0x6f, 0xd8)  # 天蓝
        ground = QColor(0x6b, 0x44, 0x22)  # 地褐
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
            lw = 36 if major else 22  # 主刻度线更长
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
            # 顶缘绿色 CMD 字样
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

        # 本机符号（黑白 W 形）：不随天地旋转，固定在几何中心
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

        # ADI 内缘细线描边（与天地分界区分层）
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
        # 固定带宽：波音高度带略宽（含右侧 VSI 细条）
        if profile == "boeing_alt":
            self.setFixedWidth(94)
        elif profile == "boeing_ias":
            self.setFixedWidth(78)
        else:
            self.setFixedWidth(72)
        self.setMinimumHeight(130)

    def configure(self, major: float, min_v: float, max_v: float) -> None:
        """主刻度步长、允许的最小/最大显示值（用于刻度范围与夹持）。"""
        self._major = major
        self._min_v = min_v
        self._max_v = max_v

    def set_target_altitude(self, ft: float) -> None:
        """预选高度（英尺），仅 boeing_alt 顶窗洋红字使用。"""
        self._target_alt = ft
        self.update()

    def set_vsi_fpm(self, fpm: float) -> None:
        """垂直速度 ft/min，仅 boeing_alt 右侧 VSI 游标。"""
        self._vsi_fpm = fpm
        self.update()

    def set_value(self, v: float) -> None:
        """当前主读数；夹紧在 [min_v, max_v] 避免刻度越界。"""
        v = max(self._min_v, min(self._max_v, v))
        if abs(v - self._value) > 1e-3:
            self._value = v
            self.update()

    def _mach_demo(self) -> float:
        """IAS→马赫演示换算（非气动模型，仅装饰顶窗）。"""
        return max(0.0, min(0.92, (self._value - 40.0) / 520.0))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        if self._profile.startswith("boeing"):
            self._paint_boeing(painter, w, h)
            return

        # ---------- generic：水平渐变灰带 + 琥珀色当前值三角 ----------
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
        painter.setBrush(QColor(255, 215, 0, 60))  # 半透明琥珀填充
        painter.drawPath(path)

        # 顶/中/底：标签、当前值大字、单位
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
        """波音式：深灰主带 + 黑底白字窗；高度带右侧留 VSI 窄列。"""
        vsi_w = 18 if self._profile == "boeing_alt" else 0
        tw = w - vsi_w
        painter.fillRect(0, 0, tw, h, QColor(34, 36, 40))
        if vsi_w:
            painter.fillRect(tw, 0, vsi_w, h, QColor(20, 22, 24))  # VSI 列略更深
            painter.setPen(QPen(QColor(55, 58, 64), 1))
            painter.drawLine(tw, 0, tw, h)

        cx = tw / 2
        px_per_unit = 3.35 if self._profile == "boeing_alt" else 3.45  # 刻度密度（像素/单位）
        center_y = h / 2

        if self._profile == "boeing_ias" and self._value > self._vmax_kt - 35:
            # 接近最大使用空速：右侧红斜纹警告区
            x0 = tw - 10
            painter.setPen(QPen(QColor(200, 40, 40), 2))
            for yy in range(28, h - 18, 8):
                painter.drawLine(QPointF(x0, yy), QPointF(tw - 2, yy + 4))

        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        if self._profile == "boeing_ias":
            painter.setPen(QColor(0xe8, 0x50, 0xd0))  # 洋红：马赫窗
            mach = self._mach_demo()
            painter.drawText(QRectF(2, 3, tw - 4, 14), Qt.AlignmentFlag.AlignHCenter, f"{mach:.2f}")
        elif self._profile == "boeing_alt":
            painter.setPen(QColor(0xe8, 0x50, 0xd0))  # 洋红：预选高度百英尺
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

        # 中央黑色圆角窗 + 大白字当前值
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
            painter.setPen(QColor(0x50, 0xd0, 0x68))  # 绿色 STD 字样
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            painter.drawText(QRectF(0, h - 30, tw, 14), Qt.AlignmentFlag.AlignHCenter, "STD")
            self._paint_vsi(painter, tw, w, h, center_y)

    def _paint_vsi(self, painter: QPainter, tw: int, w: int, h: int, center_y: float) -> None:
        """高度带右侧：水平刻度 + 按 ±2200 fpm 归一化的白色 VSI 游标。"""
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
        self.setMinimumHeight(48)  # 与 pfd_panel 固定高度配合，保证弧带可读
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
        # 波音：更深黑底；非波音：略浅灰蓝底
        bg = QColor(8, 9, 11) if self._boeing else QColor(22, 24, 30)
        painter.fillRect(self.rect(), bg)

        painter.setPen(QPen(QColor(45, 50, 58), 1))
        painter.drawLine(0, 0, w, 0)

        cx = w / 2
        scale = max(1.0, h / 40.0)
        # 航向刻度水平密度：随高度略放大，有上限避免过密
        px_per_deg = (3.05 if self._boeing else 3.2) * min(1.35, scale * 0.55 + 0.72)
        hdg = self._heading
        deg_span = w / px_per_deg + 20
        d0 = int(-deg_span // 5) * 5
        d1 = int(deg_span // 5) * 5 + 5

        if self._boeing:
            # ----- 圆弧几何：圆心在屏下方，露出上方一段弧；刻度沿径向 -----
            y_top = max(5.0, h * 0.08)  # 弧顶距控件顶边
            R = max(float(w) * 0.44, float(h) * 1.02, 125.0)  # 半径越大弧越平，越小越鼓
            cx_arc = w / 2.0
            cy_arc = y_top + R
            th_max = math.asin(min(0.999, max(0.18, (w / 2.0 - 14.0) / R)))  # 可见半角（弧度）

            arc_pen = QPen(QColor(92, 96, 108), max(1.2, h / 34.0))
            painter.setPen(arc_pen)
            arc_path = QPainterPath()
            nseg = max(28, int(w / 10))
            for i in range(nseg + 1):
                u = -th_max + (2 * th_max * i / nseg)  # 从弧左到弧右均匀采样角
                ax = cx_arc + R * math.sin(u)
                ay = cy_arc - R * math.cos(u)
                if i == 0:
                    arc_path.moveTo(ax, ay)
                else:
                    arc_path.lineTo(ax, ay)
            painter.drawPath(arc_path)

            # 每 5° 一刻度：沿弧外缘 → 向内径向拉线；十位航向加数字标签
            fs = max(8, min(13, int(h * 0.20)))
            painter.setFont(QFont("Segoe UI", fs))
            for delta in range(d0, d1 + 1, 5):
                s = delta * px_per_deg
                if abs(s) >= R * 0.998:
                    continue
                th = math.asin(max(-0.998, min(0.998, s / R)))
                if abs(th) > th_max + 0.015:
                    continue
                ox = cx_arc + R * math.sin(th)
                oy = cy_arc - R * math.cos(th)
                h_at = hdg + delta
                major = int(round(h_at)) % 360
                if major < 0:
                    major += 360
                tick_maj = max(12.0, h * 0.26)
                tick_min = max(6.5, h * 0.14)
                r_in_maj = R - tick_maj
                r_in_min = R - tick_min
                if major % 10 == 0:
                    painter.setPen(QColor(220, 224, 235))
                    ix = cx_arc + r_in_maj * math.sin(th)
                    iy = cy_arc - r_in_maj * math.cos(th)
                    painter.drawLine(QPointF(ox, oy), QPointF(ix, iy))
                    painter.drawText(
                        QRectF(ix - 24, max(1.0, iy - tick_maj - fs - 4), 48, max(15.0, h * 0.30)),
                        Qt.AlignmentFlag.AlignHCenter,
                        f"{major:03d}",
                    )
                else:
                    painter.setPen(QColor(120, 125, 138))
                    ix = cx_arc + r_in_min * math.sin(th)
                    iy = cy_arc - r_in_min * math.cos(th)
                    painter.drawLine(QPointF(ox, oy), QPointF(ix, iy))

            # 预选航向：洋红三角贴在弧上，顶点朝弧心方向
            dh = ((self._selected_heading - hdg + 540.0) % 360.0) - 180.0
            ds = dh * px_per_deg
            if abs(ds) < R * 0.998:
                th_sel = math.asin(max(-0.998, min(0.998, ds / R)))
                ox = cx_arc + R * math.sin(th_sel)
                oy = cy_arc - R * math.cos(th_sel)
                tri_h = max(13.0, h * 0.27)
                rx, ry = math.sin(th_sel), -math.cos(th_sel)
                tip_x = ox - rx * tri_h * 0.38
                tip_y = oy - ry * tri_h * 0.38
                bx = ox - rx * 5
                by = oy - ry * 5
                pxp = -ry * 7.5
                pyp = rx * 7.5
                painter.setPen(QPen(QColor(0xE8, 0x50, 0xD0), 2))
                painter.setBrush(QColor(0xE8, 0x50, 0xD0))
                tri = QPainterPath()
                tri.moveTo(tip_x, tip_y)
                tri.lineTo(bx - pxp, by - pyp)
                tri.lineTo(bx + pxp, by + pyp)
                tri.closeSubpath()
                painter.drawPath(tri)

            painter.setPen(QColor(0x50, 0xD0, 0x68))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(8, h - 6, "MAG")

            # 弧顶白色参考三角：对应当前航迹在弧上的「机头」位置
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.setBrush(QColor(255, 255, 255))
            apex_y = y_top + 1
            tri_ref = QPainterPath()
            tri_ref.moveTo(cx, apex_y)
            tri_ref.lineTo(cx - 9, apex_y + 15)
            tri_ref.lineTo(cx + 9, apex_y + 15)
            tri_ref.closeSubpath()
            painter.drawPath(tri_ref)

            # 底部大号：当前磁航向（与弧上刻度一致）
            painter.setPen(QColor(255, 255, 255))
            bf = max(11, min(17, int(h * 0.26)))
            painter.setFont(QFont("Segoe UI", bf, QFont.Weight.Bold))
            painter.drawText(
                QRectF(cx - 52, h - max(20.0, h * 0.40), 104, max(17.0, h * 0.34)),
                Qt.AlignmentFlag.AlignHCenter,
                f"{int(hdg):03d}",
            )
            return

        # ---------- 非波音：直线刻度带（底边为基准线）----------
        center_y = h * (0.50 if h >= 56 else 0.55)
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

        dh = ((self._selected_heading - hdg + 540.0) % 360.0) - 180.0
        sx = cx + dh * px_per_deg
        if 8 < sx < w - 8:
            painter.setPen(QPen(QColor(0xE8, 0x50, 0xD0), 2))
            painter.setBrush(QColor(0xE8, 0x50, 0xD0))
            tri = QPainterPath()
            tri_h = max(12.0, h * 0.28)
            tri.moveTo(sx, center_y - tri_h)
            tri.lineTo(sx - 7, center_y - 4)
            tri.lineTo(sx + 7, center_y - 4)
            tri.closeSubpath()
            painter.drawPath(tri)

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
        self.setMinimumSize(120, 80)

    def range_nm(self) -> float:
        return self._range_nm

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
        r = min(w, h) / 2 - 28  # 最外距离环半径（留出罗盘字与边距）

        # 径向渐变：略亮绿 → 深绿（类 MFD 海图底）
        bg = QLinearGradient(0, 0, w, h)
        bg.setColorAt(0, QColor(8, 22, 18))
        bg.setColorAt(1, QColor(4, 12, 10))
        painter.fillRect(self.rect(), bg)

        # 距离环：1/3、2/3、全距 三圈墨绿细线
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
        painter.setBrush(QColor(220, 80, 200, 90))  # 航路点菱形半透明填充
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

        # 外框与四角文字：RNG / HDG / 模式说明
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
    """垂直状态显示（VSD）：沿航迹距离—高度剖面、地形与计划航迹（置于 ND 玫瑰图下方）。"""

    # 与 ND 航路点径向比例对应的沿航迹距离比例，及相对本机高度的偏移（演示用）
    _WAYPOINT_FRACS: tuple[tuple[float, float], ...] = (
        (0.42, 0.0),
        (0.55, 220.0),
        (0.68, 480.0),
    )

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._range_nm = 80.0
        self._altitude_ft = 3500.0
        self._vsi_fpm = 0.0
        self.setMinimumSize(120, 64)

    def set_range_nm(self, nm: float) -> None:
        self._range_nm = max(5.0, nm)
        self.update()

    def set_altitude_ft(self, ft: float) -> None:
        self._altitude_ft = ft
        self.update()

    def set_vertical_speed_fpm(self, fpm: float) -> None:
        self._vsi_fpm = fpm
        self.update()

    def _terrain_msl_ft(self, d_nm: float) -> float:
        """沿前方距离 d_nm 的合成地形 MSL（英尺），正弦叠加模拟起伏。"""
        return (
            1050.0
            + 420.0 * math.sin(d_nm * 0.22)
            + 260.0 * math.sin(d_nm * 0.55 + 0.9)
            + 140.0 * math.sin(d_nm * 1.05 + 2.1)
        )

    def _x_for_nm(self, d_nm: float, plot: QRectF) -> float:
        return plot.left() + (d_nm / self._range_nm) * plot.width()

    def _y_for_alt(self, alt_ft: float, plot: QRectF, lo: float, hi: float) -> float:
        t = (alt_ft - lo) / (hi - lo) if hi > lo else 0.5
        return plot.bottom() - t * plot.height()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        # 背景：比 ND 略深的竖向渐变
        bg = QLinearGradient(0, 0, w, h)
        bg.setColorAt(0, QColor(6, 18, 14))
        bg.setColorAt(1, QColor(3, 10, 8))
        painter.fillRect(self.rect(), bg)

        # plot：绘图区；右侧 margin_r 留给高度刻度数字
        margin_l, margin_r, margin_t, margin_b = 6, 52, 18, 12
        plot = QRectF(margin_l, margin_t, w - margin_l - margin_r, h - margin_t - margin_b)

        # 垂直轴窗口：以本机高度为中心，上下 span 不对称略偏多上方（爬升空间）
        cy = self._altitude_ft
        span = 14000.0
        alt_lo = cy - span * 0.38
        alt_hi = cy + span * 0.62

        n = max(16, int(plot.width() / 6))
        terrain_pts: list[QPointF] = []
        for i in range(n + 1):
            d = self._range_nm * (i / n)
            x = self._x_for_nm(d, plot)
            ta = self._terrain_msl_ft(d)
            y = self._y_for_alt(ta, plot, alt_lo, alt_hi)
            terrain_pts.append(QPointF(x, y))

        # 地形填充：多边形 + 绿系纵向渐变
        floor_y = plot.bottom() + 4
        terrain_poly = QPainterPath()
        terrain_poly.moveTo(terrain_pts[0].x(), floor_y)
        for p in terrain_pts:
            terrain_poly.lineTo(p.x(), p.y())
        terrain_poly.lineTo(terrain_pts[-1].x(), floor_y)
        terrain_poly.closeSubpath()

        g = QLinearGradient(0, plot.top(), 0, plot.bottom())
        g.setColorAt(0.0, QColor(35, 95, 42))
        g.setColorAt(0.55, QColor(22, 62, 32))
        g.setColorAt(1.0, QColor(12, 38, 22))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(g)
        painter.drawPath(terrain_poly)

        # 地形顶线轮廓
        painter.setPen(QPen(QColor(55, 130, 72), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(len(terrain_pts) - 1):
            painter.drawLine(terrain_pts[i], terrain_pts[i + 1])

        # 洋红虚线：简化垂直剖面航迹（末段略受 VSI 影响）
        path_pts: list[tuple[float, float]] = [(0.0, self._altitude_ft)]
        for frac, dalt in self._WAYPOINT_FRACS:
            d_nm = frac * self._range_nm
            path_pts.append((d_nm, self._altitude_ft + dalt))
        path_pts.append((self._range_nm, self._altitude_ft + 320.0 + self._vsi_fpm * 0.02))

        painter.setPen(QPen(QColor(220, 80, 200), 2, Qt.PenStyle.DashLine))
        for i in range(len(path_pts) - 1):
            d0, a0 = path_pts[i]
            d1, a1 = path_pts[i + 1]
            p0 = QPointF(self._x_for_nm(d0, plot), self._y_for_alt(a0, plot, alt_lo, alt_hi))
            p1 = QPointF(self._x_for_nm(d1, plot), self._y_for_alt(a1, plot, alt_lo, alt_hi))
            painter.drawLine(p0, p1)

        # 本机：黄色菱形标在当前高度、距离 0 处
        ac = QPointF(self._x_for_nm(0.0, plot), self._y_for_alt(self._altitude_ft, plot, alt_lo, alt_hi))
        painter.setPen(QPen(QColor(255, 215, 0), 2))
        painter.setBrush(QColor(255, 215, 0, 160))
        sz = max(3.5, min(5.5, h * 0.06))
        dia = QPainterPath()
        dia.moveTo(ac.x(), ac.y() - sz)
        dia.lineTo(ac.x() + sz, ac.y())
        dia.lineTo(ac.x(), ac.y() + sz)
        dia.lineTo(ac.x() - sz, ac.y())
        dia.closeSubpath()
        painter.drawPath(dia)

        # 底边距离刻度：0 / 半距 / 全距
        painter.setPen(QColor(100, 140, 120))
        painter.setFont(QFont("Segoe UI", 7))
        for lab, frac in (("0", 0.0), ("½", 0.5), ("RNG", 1.0)):
            x = plot.left() + frac * plot.width()
            painter.drawLine(QPointF(x, plot.bottom()), QPointF(x, plot.bottom() + 3))
            tw = 36 if lab == "RNG" else 18
            painter.drawText(QRectF(x - tw / 2, plot.bottom() + 4, tw, 11), Qt.AlignmentFlag.AlignCenter, lab)

        # 右侧：每 2000ft 一条刻度 + 标签（K 简写或整数）
        step = 2000
        a0 = int(alt_lo // step) * step
        a = a0
        while a <= alt_hi + 1:
            if a >= alt_lo - 1:
                y = self._y_for_alt(float(a), plot, alt_lo, alt_hi)
                if plot.top() - 2 <= y <= plot.bottom() + 2:
                    painter.setPen(QColor(75, 110, 92))
                    painter.drawLine(QPointF(plot.right(), y), QPointF(plot.right() + 4, y))
                    painter.setPen(QColor(160, 195, 175))
                    if a == 0:
                        lab = "0"
                    elif a % 1000 == 0:
                        lab = f"{a // 1000}K"
                    else:
                        lab = str(int(a))
                    painter.drawText(
                        QRectF(plot.right() + 6, y - 6, margin_r - 8, 12),
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                        lab,
                    )
            a += step

        painter.setPen(QColor(140, 175, 155))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.drawText(margin_l, 14, "VSD")
        painter.setFont(QFont("Segoe UI", 7))
        painter.drawText(int(max(plot.left(), plot.right() - 70)), 14, f"{int(self._altitude_ft)} FT")

        painter.setPen(QPen(QColor(55, 120, 90), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(2, 2, w - 4, h - 4, 4, 4)
        painter.setPen(QColor(85, 120, 100))
        painter.setFont(QFont("Segoe UI", 6))
        painter.drawText(margin_l, h - 5, f"RNG {self._range_nm:.0f} NM  ·  地形模拟")


class SlipSkidBall(QWidget):
    """简易侧滑球（装饰 + 轻微绑定横滚变化）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._offset = 0.0
        self.setFixedSize(96, 30)  # 固定细长条，置于航向带下方居中

    def set_slip(self, offset: float) -> None:
        """侧滑量 [-1,1]，映射为小球水平偏移。"""
        self._offset = max(-1.0, min(1.0, offset))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        # 槽：深灰底 + 圆角边框
        painter.setBrush(QColor(30, 32, 40))
        painter.setPen(QPen(QColor(70, 75, 90), 1))
        painter.drawRoundedRect(2, 2, w - 4, h - 4, 6, 6)

        # 小球随 _offset 水平移动；中线琥珀色为基准
        cx = w / 2 + self._offset * (w / 2 - 18)
        cy = h / 2
        painter.setBrush(QColor(220, 225, 235))
        painter.setPen(QPen(QColor(100, 105, 120), 1))
        painter.drawEllipse(QPointF(cx, cy), 10, 10)

        painter.setPen(QPen(QColor(255, 215, 0), 1))
        painter.drawLine(QPointF(w / 2, 4), QPointF(w / 2, h - 4))
