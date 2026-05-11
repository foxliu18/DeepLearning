# -*- coding: utf-8 -*-
"""UAS 地面站综合显控：PFD / ND + 遥测 / 飞行阶段 / 指令上行 / EICAS（1920×1080 MIL 风格布局）。"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from instruments import (
    AttitudeIndicator,
    FlightState,
    HeadingTape,
    NavigationDisplay,
    SlipSkidBall,
    VerticalTape,
)
from mil_theme import apply_mil_palette
from mission_panels import (
    CasLevel,
    CasMessage,
    CommandSendPanel,
    EicasPanel,
    EngineLeftStack,
    FlightPhasePanel,
    QuickCommandStrip,
    TelemetryPanel,
)


@dataclass
class UASState:
    mode: str = "GUIDED"
    armed: bool = False
    flight_phase: str = "PRE-FLIGHT"
    battery_v: float = 22.8
    battery_pct: float = 92.0
    link_dbm: float = -52.0
    gps_sats: int = 14
    gps_fix: str = "3D DGPS"
    lat: float = 39.9042
    lon: float = 116.4074
    agl_m: float = 120.0
    gspeed_ms: float = 18.0
    vs_ms: float = 0.6
    eicas: list[CasMessage] = field(default_factory=list)
    # 双发主参数（演示）
    eng1_n1: float = 78.0
    eng2_n1: float = 77.4
    eng1_n2: float = 96.2
    eng2_n2: float = 96.0
    eng1_egt: float = 615.0
    eng2_egt: float = 612.0
    eng1_ff: float = 1050.0
    eng2_ff: float = 1044.0
    eng1_oil: float = 44.5
    eng2_oil: float = 43.8
    # 活门/关断（演示逻辑，符合 OPEN/CLSD 通断显示习惯）
    valve_bleed_1: bool = True
    valve_bleed_2: bool = True
    valve_start_air: bool = False
    valve_fuel_sov_1: bool = True
    valve_fuel_sov_2: bool = True
    valve_hpsov_1: bool = True
    valve_hpsov_2: bool = True
    valve_ign_arm: bool = True
    selected_heading: float = 135.0


class FlightSimulator:
    """飞行力学平滑 + UAS 遥测 / 阶段 / CAS 演示。"""

    def __init__(self) -> None:
        self.state = FlightState()
        self.uas = UASState()
        self._tp, self._tr = 0.0, 0.0
        self._ti, self._ta, self._th = 120.0, 3500.0, 45.0
        self._sp = 0.0
        self._tick_count = 0
        self._cas_ttl: list[tuple[CasMessage, int]] = []
        self._flash_cas: list[tuple[CasMessage, int]] = []
        self._decay_cas()

    def tick(self) -> None:
        s = self.state
        u = self.uas
        if random.random() < 0.04:
            self._tp = random.uniform(-18, 18)
            self._tr = random.uniform(-25, 25)
        if random.random() < 0.03:
            self._ti = random.uniform(95, 165)
            self._ta = random.uniform(2800, 4200)
        if random.random() < 0.02:
            self._th = (self._th + random.uniform(-40, 40)) % 360.0

        def lerp(a: float, b: float, t: float) -> float:
            return a + (b - a) * t

        t = 0.08
        s.pitch = lerp(s.pitch, self._tp, t)
        s.roll = lerp(s.roll, self._tr, t)
        s.ias = lerp(s.ias, self._ti, t * 0.7)
        s.altitude = lerp(s.altitude, self._ta, t * 0.5)
        dh = ((self._th - s.heading + 540) % 360) - 180
        s.heading = (s.heading + dh * t * 0.6) % 360.0
        self._sp = max(-1.0, min(1.0, self._sp + random.uniform(-0.06, 0.06)))
        self._sp *= 0.92
        self._sp += s.roll * 0.0015

        # 遥测派生（演示）
        u.gspeed_ms = max(0.0, s.ias * 0.5144 + random.uniform(-0.3, 0.3))
        u.vs_ms = s.pitch * 0.12 + random.uniform(-0.15, 0.15)
        u.agl_m = max(0.0, s.altitude * 0.3048 * 0.35 + random.uniform(-2, 2))
        u.battery_v = max(20.2, u.battery_v - random.uniform(0, 0.002))
        u.battery_pct = max(18.0, min(100.0, (u.battery_v - 20.0) / 2.8 * 100.0))
        u.link_dbm = max(-88.0, min(-42.0, u.link_dbm + random.uniform(-1.2, 1.2)))
        u.gps_sats = max(8, min(18, u.gps_sats + random.choice([-1, 0, 0, 0, 1])))
        u.lat += 1e-5 * random.uniform(-1, 1) + 1e-6 * u.gspeed_ms * random.uniform(0.5, 1.0)
        u.lon += 1e-5 * random.uniform(-1, 1) + 1e-6 * u.gspeed_ms * random.uniform(0.5, 1.0)

        self._update_engines(s, u)

        self._update_phase()
        self._tick_count += 1
        self._maybe_push_cas()
        self._decay_cas()

    def _update_engines(self, s: FlightState, u: UASState) -> None:
        """由空速近似推力，更新双发 N1/N2/EGT/FF/OIL（对称 + 轻微差异）。"""
        thr = (s.ias - 55.0) / 115.0
        thr = max(0.0, min(1.0, thr))
        tgt_n1 = 58.0 + thr * 32.0
        tgt_n2 = 94.0 + thr * 4.5
        tgt_egt = 480.0 + thr * 195.0 + s.pitch * 1.8
        tgt_ff = 320.0 + thr * 1050.0
        tgt_oil = 38.0 + (1.0 - thr) * 10.0

        def lerp(a: float, b: float, t: float) -> float:
            return a + (b - a) * t

        te = 0.11
        u.eng1_n1 = lerp(u.eng1_n1, tgt_n1 + random.uniform(-1.1, 1.1), te)
        u.eng2_n1 = lerp(u.eng2_n1, tgt_n1 + random.uniform(-0.6, 0.9), te)
        u.eng1_n2 = lerp(u.eng1_n2, tgt_n2 + random.uniform(-0.35, 0.35), te)
        u.eng2_n2 = lerp(u.eng2_n2, tgt_n2 + random.uniform(-0.4, 0.3), te)
        u.eng1_egt = lerp(u.eng1_egt, tgt_egt + random.uniform(-6, 6) + (u.eng1_n1 - tgt_n1) * 2.2, te)
        u.eng2_egt = lerp(u.eng2_egt, tgt_egt + random.uniform(-5, 5) + (u.eng2_n1 - tgt_n1) * 2.0, te)
        u.eng1_ff = lerp(u.eng1_ff, tgt_ff + random.uniform(-25, 25), te * 0.8)
        u.eng2_ff = lerp(u.eng2_ff, tgt_ff + random.uniform(-30, 20), te * 0.8)
        u.eng1_oil = lerp(u.eng1_oil, tgt_oil + random.uniform(-0.6, 0.6), te * 0.5)
        u.eng2_oil = lerp(u.eng2_oil, tgt_oil + random.uniform(-0.5, 0.5), te * 0.5)

        # 活门：引气随 N1；起动空气低推力/风车；燃油 SOV 常通；HPSOV 随高压；点火预位随运转
        u.valve_bleed_1 = u.eng1_n1 > 59.0
        u.valve_bleed_2 = u.eng2_n1 > 59.0
        u.valve_start_air = thr < 0.28 and (u.eng1_n1 > 18.0 or u.eng2_n1 > 18.0) and (u.eng1_n1 < 71.0 or u.eng2_n1 < 71.0)
        u.valve_fuel_sov_1 = True
        u.valve_fuel_sov_2 = True
        u.valve_hpsov_1 = u.eng1_n1 > 22.0
        u.valve_hpsov_2 = u.eng2_n1 > 22.0
        u.valve_ign_arm = u.eng1_n1 > 48.0 or u.eng2_n1 > 48.0

        dh = ((s.heading + 12.0 - u.selected_heading + 540.0) % 360.0) - 180.0
        u.selected_heading = (u.selected_heading + dh * 0.04) % 360.0

    def _update_phase(self) -> None:
        s = self.state
        u = self.uas
        alt_ft = s.altitude
        if alt_ft < 1800:
            u.flight_phase = "TAKEOFF / 起飞"
        elif alt_ft < 3200:
            u.flight_phase = "CLIMB / 上升"
        elif alt_ft < 4000:
            u.flight_phase = "CRUISE / 巡航"
        else:
            u.flight_phase = "DESCENT / 下降"

    def _maybe_push_cas(self) -> None:
        if self._tick_count % 120 != 0:
            return
        roll = random.random()
        if roll < 0.15:
            self._cas_ttl.append((CasMessage(CasLevel.CAUTION, "FUEL RESERVE — 燃油余量注意"), 90))
        elif roll < 0.28:
            self._cas_ttl.append((CasMessage(CasLevel.ADVISORY, "ADS-B OUT OFF — 演示"), 70))
        elif roll < 0.32:
            self._cas_ttl.append((CasMessage(CasLevel.WARNING, "LINK MARGINAL — 链路裕度低"), 45))
        elif roll < 0.38:
            self._cas_ttl.append((CasMessage(CasLevel.STATUS, "WAYPOINT SEQUENCING"), 60))

    def _decay_cas(self) -> None:
        new: list[tuple[CasMessage, int]] = []
        for m, ttl in self._cas_ttl:
            if ttl > 1:
                new.append((m, ttl - 1))
        self._cas_ttl = new

        flash: list[CasMessage] = []
        flash_new: list[tuple[CasMessage, int]] = []
        for m, ttl in self._flash_cas:
            if ttl > 1:
                flash.append(m)
                flash_new.append((m, ttl - 1))
        self._flash_cas = flash_new

        base = [
            CasMessage(CasLevel.STATUS, "GCS DATA LINK OK"),
            CasMessage(CasLevel.ADVISORY, "GPS SBAS AVAILABLE"),
        ]
        self.uas.eicas = flash + base + [m for m, _ in self._cas_ttl]

    def flash_uplink(self, cmd: str) -> None:
        short = cmd[:40] + ("…" if len(cmd) > 40 else "")
        self._flash_cas.insert(0, (CasMessage(CasLevel.STATUS, f"UPLINK ACK {short}"), 55))


class CenterRatioColumn(QWidget):
    """中间列：上部固定为总可用高度的 3/4（PFD|ND），下部 1/4 为控制区。"""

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


def _build_pfd_panel(win: "GroundStationWindow") -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(1, 1, 3, 1)
    layout.setSpacing(2)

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
        lbl.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        lbl.setStyleSheet("color:#40c860;")
        bl.addWidget(lbl)
        fma.addWidget(box, stretch=1)
    layout.addLayout(fma)

    row = QHBoxLayout()
    row.setSpacing(4)

    win.tape_ias = VerticalTape("IAS", "kt", profile="boeing_ias")
    win.tape_ias.configure(10.0, 40.0, 340.0)

    win.attitude = AttitudeIndicator()
    win.attitude.setMinimumSize(160, 120)

    win.tape_alt = VerticalTape("ALT", "ft", profile="boeing_alt")
    win.tape_alt.configure(100.0, -500.0, 20000.0)

    row.addWidget(win.tape_ias)
    row.addWidget(win.attitude, stretch=1)
    row.addWidget(win.tape_alt)
    layout.addLayout(row, stretch=1)

    bottom = QHBoxLayout()
    bottom.setSpacing(4)
    win.slip = SlipSkidBall()
    win.heading = HeadingTape()
    win.heading.set_boeing_style(True)
    win.heading.setFixedHeight(40)
    bottom.addWidget(win.slip)
    bottom.addWidget(win.heading, stretch=1)
    layout.addLayout(bottom)

    panel.setMinimumWidth(440)
    panel.setMinimumHeight(200)
    return panel


def _build_nd_panel(win: "GroundStationWindow") -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(1, 1, 3, 1)
    layout.setSpacing(0)

    win.nd = NavigationDisplay()
    win.nd.setMinimumSize(160, 120)
    layout.addWidget(win.nd, stretch=1)

    panel.setMinimumWidth(400)
    panel.setMinimumHeight(200)
    return panel


def _build_left_column(win: "GroundStationWindow") -> QWidget:
    """左侧：飞行阶段 + 遥测；下方发动机数字/趋势/活门。"""
    w = QWidget()
    vl = QVBoxLayout(w)
    vl.setContentsMargins(2, 2, 6, 2)
    vl.setSpacing(6)

    win.phase_panel = FlightPhasePanel()
    win.phase_panel.setMaximumHeight(100)
    win.phase_panel.setMinimumHeight(84)
    vl.addWidget(win.phase_panel, 0)

    win.telemetry_panel = TelemetryPanel()
    vl.addWidget(win.telemetry_panel, stretch=2)

    win.engine_stack = EngineLeftStack()
    win.engine_stack.setMinimumHeight(420)
    vl.addWidget(win.engine_stack, stretch=3)

    w.setFixedWidth(356)
    return w


def _build_center_column(win: "GroundStationWindow") -> QWidget:
    """中间列：上 3/4 为 PFD|ND（铺满该高度），下 1/4 为快捷控制（完整指令在右侧）。"""
    top = QWidget()
    h = QHBoxLayout(top)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    pf = _build_pfd_panel(win)
    nd = _build_nd_panel(win)
    pol = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    pf.setSizePolicy(pol)
    nd.setSizePolicy(pol)
    h.addWidget(pf, stretch=1)
    h.addWidget(nd, stretch=1)

    win.quick_strip = QuickCommandStrip()
    return CenterRatioColumn(top, win.quick_strip)


def _build_right_column(win: "GroundStationWindow") -> QWidget:
    """右侧：EICAS（上）+ 完整指令面板与回报日志（下，主操作区）。"""
    w = QWidget()
    vl = QVBoxLayout(w)
    vl.setContentsMargins(4, 1, 2, 1)
    vl.setSpacing(6)

    win.eicas_panel = EicasPanel(compact=True)
    win.eicas_panel.setMinimumHeight(132)
    win.eicas_panel.setMaximumHeight(220)
    vl.addWidget(win.eicas_panel, 0, Qt.AlignmentFlag.AlignTop)

    win.command_panel = CommandSendPanel()
    vl.addWidget(win.command_panel, stretch=1)

    w.setMinimumWidth(380)
    w.setMaximumWidth(520)
    return w


class GroundStationWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("UAS GCS — PFD / ND / TELEM / EICAS (MIL-style)")
        self.resize(1920, 1080)

        self._sim = FlightSimulator()

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        banner = QLabel(
            "UAS 综合显控 — 中间：上 3/4 PFD|ND 铺满 · 下 1/4 快捷控制 | 右：EICAS + 完整指令/回报 | 1920×1080"
        )
        banner.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        banner.setFixedHeight(20)
        banner.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        banner.setStyleSheet("color: #8aaa8a; background: #0a120e; border: 1px solid #2a4034; padding-left:8px;")
        root.addWidget(banner)

        main_row = QHBoxLayout()
        main_row.setSpacing(6)
        main_row.addWidget(_build_left_column(self), 0)
        main_row.addWidget(_build_center_column(self), 1)
        main_row.addWidget(_build_right_column(self), 0)
        root.addLayout(main_row, stretch=1)

        self.command_panel.command_sent.connect(self._on_uplink_cmd)
        self.quick_strip.command_sent.connect(self._on_quick_command)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(33)

    def _on_uplink_cmd(self, cmd: str) -> None:
        self.command_panel.append_log(f"<< ACK (SIM): {cmd}")
        self._sim.flash_uplink(cmd)

    def _on_quick_command(self, cmd: str) -> None:
        """快捷条：写入右侧主日志并走同一套上行仿真（CommandSendPanel 自身已在 emit 前写 >>）。"""
        self.command_panel.append_log(f">> {cmd}")
        self._on_uplink_cmd(cmd)

    def _telemetry_text(self) -> str:
        u = self._sim.uas
        s = self._sim.state
        lines = [
            f"MODE:   {u.mode:<12}  ARM: {'YES' if u.armed else 'NO '}",
            f"IAS:    {s.ias:6.1f} kt      HDG:  {s.heading:6.1f} deg",
            f"ALT:    {s.altitude:8.1f} ft   PITCH:{s.pitch:+6.1f} deg  ROLL:{s.roll:+6.1f} deg",
            f"BAT:    {u.battery_v:4.2f} V   {u.battery_pct:5.1f} %",
            f"LINK:   {u.link_dbm:5.1f} dBm",
            f"GPS:    {u.gps_sats:2d} SV    FIX: {u.gps_fix}",
            f"AGL:    {u.agl_m:7.1f} m",
            f"GS/VS:  {u.gspeed_ms:5.1f} / {u.vs_ms:+5.2f} m/s",
            f"LAT:    {u.lat:11.6f}  LON: {u.lon:11.6f}",
        ]
        return "\n".join(lines)

    def _on_tick(self) -> None:
        self._sim.tick()
        s = self._sim.state
        u = self._sim.uas
        self.attitude.set_attitude(s.pitch, s.roll)
        self.attitude.set_flight_director(s.pitch * 0.14, s.roll * 0.11)
        self.tape_ias.set_value(s.ias)
        self.tape_alt.set_value(s.altitude)
        self.tape_alt.set_target_altitude(round(s.altitude / 100.0) * 100.0)
        self.tape_alt.set_vsi_fpm(u.vs_ms * 196.85)
        self.heading.set_heading(s.heading)
        self.heading.set_selected_heading(u.selected_heading)
        self.slip.set_slip(self._sim._sp)
        self.nd.set_heading(s.heading)

        self.phase_panel.set_phase(self._sim.uas.flight_phase)
        self.telemetry_panel.set_body(self._telemetry_text())
        self.eicas_panel.set_messages(self._sim.uas.eicas[:9])
        self.engine_stack.update_full(self._sim.uas)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    apply_mil_palette(app)

    win = GroundStationWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
