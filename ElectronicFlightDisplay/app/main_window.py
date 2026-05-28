# -*- coding: utf-8 -*-
"""主窗口：组装左 / 中 / 右列与仿真定时器。"""

from __future__ import annotations

import os
import sys

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from app.mil_theme import apply_mil_palette
from app.simulation import FlightSimulator
from app.widgets.center_column import build_center_column
from app.widgets.left_column import build_left_column
from app.widgets.right_column import build_right_column


class GroundStationWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.engine_stack = None
        self.eicas_panel = None
        self.telemetry_panel = None
        self.phase_panel = None
        self.vsd = None
        self.nd = None
        self.slip = None
        self.heading = None
        self.tape_alt = None
        self.tape_ias = None
        self.center_command_bridge = None
        self.command_panel = None
        self.attitude = None
        self.setWindowTitle("UAS GCS")
        self.resize(1920, 1080)  # 默认全高清布局基准

        self._sim = FlightSimulator()

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # ---------- 顶栏：说明文字 + MIL 绿系底/字/边框（与 mil_theme 协调）----------
        banner = QLabel(
            "UAS 综合显控"
        )
        banner.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        banner.setFixedHeight(20)
        banner.setFont(QFont("B612", 9, QFont.Weight.DemiBold))
        banner.setStyleSheet(
            "color: #8aaa8a; background: #0a120e; border: 1px solid #2a4034; padding-left:8px;"
        )
        root.addWidget(banner)

        # ---------- 主体三列：左固定宽遥测/发动机，中 PFD|ND 伸缩，右 EICAS+指令 ----------
        main_row = QHBoxLayout()
        main_row.setSpacing(6)
        main_row.addWidget(build_left_column(self), 0)
        main_row.addWidget(build_center_column(self), 1)  # stretch=1 占中间剩余宽度
        main_row.addWidget(build_right_column(self), 0)
        root.addLayout(main_row, stretch=1)

        self.command_panel.command_sent.connect(self._on_uplink_cmd)
        self.center_command_bridge.command_sent.connect(self._on_quick_command)

        # 约 30Hz：驱动仿真步进 + 全仪表刷新（与真实显控帧率量级一致）
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(33)

    def _on_uplink_cmd(self, cmd: str) -> None:
        self.command_panel.append_log(f"<< ACK (SIM): {cmd}")
        self._sim.flash_uplink(cmd)

    def _on_quick_command(self, cmd: str) -> None:
        self.command_panel.append_log(f">> {cmd}")
        self._on_uplink_cmd(cmd)

    def _telemetry_text(self) -> str:
        """左列遥测面板多行纯文本（由仿真 state / uas 拼装，非实时绘图）。"""
        u = self._sim.uas
        s = self._sim.state
        lines = [
            f"左副翼: {-s.heading:6.1f} deg  右副翼: {s.roll:6.1f} deg ",
            f"左襟翼: {s.pitch:6.1f} deg  右襟翼: {s.pitch:6.1f} deg ",
            f"方向舵: {s.ias:6.1f} deg  升降舵: {s.heading:6.1f} deg",
            f"左油门: {s.altitude:8.1f} %  右油门: {s.pitch:+6.1f} deg  ",
            f"选速杆:  {abs(s.roll):+6.1f} %",
            f"航行灯:  {'YES' if u.battery_v > 45 else 'NO'} ",
            f"LINK:   {u.link_dbm:5.1f} dBm",
            f"GPS:    {u.gps_sats:2d} SV    FIX: {u.gps_fix}",
            f"AGL:    {u.agl_m:7.1f} m",
            f"GS/VS:  {u.gspeed_ms:5.1f} / {u.vs_ms:+5.2f} m/s",
            f"LAT:    {u.lat:11.6f}  LON: {u.lon:11.6f}",
        ]
        return "\n".join(lines)

    def _on_tick(self) -> None:
        """单帧：先推进仿真，再把状态推到各自定义绘制控件与侧列面板。"""
        self._sim.tick()
        s = self._sim.state
        u = self._sim.uas
        # PFD
        self.attitude.set_attitude(s.pitch, s.roll)
        self.attitude.set_flight_director(s.pitch * 0.14, s.roll * 0.11)  # FD 为姿态的弱耦合演示
        self.tape_ias.set_value(s.ias)
        self.tape_alt.set_value(s.altitude)
        self.tape_alt.set_target_altitude(round(s.altitude / 100.0) * 100.0)
        self.tape_alt.set_vsi_fpm(u.vs_ms * 196.85)  # m/s → ft/min
        self.heading.set_heading(s.heading)
        self.heading.set_selected_heading(u.selected_heading)
        self.slip.set_slip(self._sim._sp)
        # ND / VSD（航向共用；VSD 距离环与 ND 一致）
        self.nd.set_heading(s.heading)
        self.vsd.set_range_nm(self.nd.range_nm())
        self.vsd.set_altitude_ft(s.altitude)
        self.vsd.set_vertical_speed_fpm(u.vs_ms * 196.85)

        self.phase_panel.set_phase(self._sim.uas.flight_phase)
        self.telemetry_panel.set_body(self._telemetry_text())
        self.eicas_panel.set_messages(self._sim.uas.eicas[:9])
        self.engine_stack.update_full(self._sim.uas)


def main() -> None:
    os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")  # QML 控件朴素样式，避免主题冲突
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # 与 QSS 搭配稳定
    apply_mil_palette(app)  # 全局调色 + 样式表（见 mil_theme）

    win = GroundStationWindow()
    win.show()
    sys.exit(app.exec())
