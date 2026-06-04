# -*- coding: utf-8 -*-
"""飞行状态与仿真逻辑（与界面解耦）。"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from app.widgets.instruments import FlightState
from app.widgets.mission_panels import CasLevel, CasMessage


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
    valve_bleed_1: bool = True
    valve_bleed_2: bool = True
    valve_start_air: bool = False
    valve_fuel_sov_1: bool = True
    valve_fuel_sov_2: bool = True
    valve_hpsov_1: bool = True
    valve_hpsov_2: bool = True
    valve_ign_arm: bool = True
    selected_heading: float = 135.0
    # 控制面 / 配平 / 襟翼 / 油门（归一化或档位，供 TRIMS 仪表）
    elevator: float = 0.0
    elevator_trim: float = 0.12
    rudder: float = 0.0
    rudder_trim: float = 0.18
    aileron_l: float = 0.0
    aileron_r: float = 0.0
    flaps_l: float = 1.0  # 档位索引 0=0° 1=15° 2=25°
    flaps_r: float = 1.0
    throttle_l: float = 0.72
    throttle_r: float = 0.70


class FlightSimulator:
    """飞行力学平滑 + UAS 遥测 / 阶段 / CAS 演示。"""

    def __init__(self) -> None:
        self.state = FlightState()
        self.uas = UASState()
        self._tp, self._tr = 0.0, 0.0
        self._ti, self._ta, self._th = 120.0, 3500.0, 45.0
        self._sp = 0.0
        self._tick_count = 0
        self._tgt_elev = 0.0
        self._tgt_rud = 0.0
        self._tgt_ail = 0.0
        self._tgt_flaps = 1.0
        self._cas_ttl: list[tuple[CasMessage, int]] = []
        self._flash_cas: list[tuple[CasMessage, int]] = []
        self._decay_cas()

    def tick(self) -> None:
        """单仿真步：随机游走目标 + 一阶平滑到 FlightState，并派生 UAS 遥测字段。"""
        s = self.state
        u = self.uas
        # 周期性随机化目标：俯仰/横滚、IAS/高度、航向（演示用，非物理模型）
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

        t = 0.08  # 平滑系数（越大跟随越快）
        s.pitch = lerp(s.pitch, self._tp, t)
        s.roll = lerp(s.roll, self._tr, t)
        s.ias = lerp(s.ias, self._ti, t * 0.7)
        s.altitude = lerp(s.altitude, self._ta, t * 0.5)
        # 航向按最短角差转向目标 _th
        dh = ((self._th - s.heading + 540) % 360) - 180
        s.heading = (s.heading + dh * t * 0.6) % 360.0
        # 侧滑：随机游走 + 横滚耦合，供 PFD 小球显示
        self._sp = max(-1.0, min(1.0, self._sp + random.uniform(-0.06, 0.06)))
        self._sp *= 0.92
        self._sp += s.roll * 0.0015

        # 由飞行状态推导遥测（部分带噪声）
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
        self._update_controls(s, u)

        self._update_phase()
        self._tick_count += 1
        self._maybe_push_cas()
        self._decay_cas()

    def _update_engines(self, s: FlightState, u: UASState) -> None:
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

    def _update_controls(self, s: FlightState, u: UASState) -> None:
        """由姿态 / 侧滑 / 阶段推导舵面与油门演示值。"""
        if random.random() < 0.025:
            self._tgt_elev = random.uniform(-0.55, 0.55)
            self._tgt_rud = random.uniform(-0.65, 0.65)
            self._tgt_ail = random.uniform(-0.75, 0.75)

        alt_ft = s.altitude
        if alt_ft < 900:
            self._tgt_flaps = 2.0  # 25°
        elif alt_ft < 2200:
            self._tgt_flaps = random.choice([1.0, 1.0, 0.0])  # 15° 或 0°
        else:
            self._tgt_flaps = 0.0

        def lerp(a: float, b: float, t: float) -> float:
            return a + (b - a) * t

        tc = 0.14
        u.elevator = lerp(u.elevator, max(-1.0, min(1.0, s.pitch / 18.0 + self._tgt_elev * 0.35)), tc)
        roll_norm = max(-1.0, min(1.0, s.roll / 25.0 + self._tgt_ail * 0.4))
        diff = max(-0.35, min(0.35, s.roll / 50.0))
        tgt_l = max(-1.0, min(1.0, roll_norm + diff))
        tgt_r = max(-1.0, min(1.0, roll_norm - diff))
        u.aileron_l = lerp(u.aileron_l, tgt_l, tc)
        u.aileron_r = lerp(u.aileron_r, tgt_r, tc)
        u.rudder = lerp(
            u.rudder,
            max(-1.0, min(1.0, self._sp * 0.55 + self._tgt_rud * 0.45)),
            tc,
        )
        u.elevator_trim = lerp(u.elevator_trim, self._tgt_elev * 0.5, tc * 0.35)
        u.rudder_trim = lerp(u.rudder_trim, self._tgt_rud * 0.45, tc * 0.35)
        flap_noise_l = random.uniform(-0.04, 0.04)
        flap_noise_r = random.uniform(-0.04, 0.04)
        u.flaps_l = lerp(u.flaps_l, max(0.0, min(2.0, self._tgt_flaps + flap_noise_l)), tc * 0.6)
        u.flaps_r = lerp(u.flaps_r, max(0.0, min(2.0, self._tgt_flaps + flap_noise_r)), tc * 0.6)

        thr = (s.ias - 55.0) / 115.0
        thr = max(0.0, min(1.0, thr))
        thr_norm = thr * 2.0 - 1.0
        u.throttle_l = lerp(u.throttle_l, max(-1.0, min(1.0, thr_norm + (u.eng1_n1 - 78.0) * 0.008)), tc * 0.85)
        u.throttle_r = lerp(u.throttle_r, max(-1.0, min(1.0, thr_norm + (u.eng2_n1 - 78.0) * 0.008)), tc * 0.85)

    def _update_phase(self) -> None:
        s = self.state
        u = self.uas
        alt_ft = s.altitude
        if alt_ft < 800:
            u.flight_phase = "TAKEOFF / 起飞离地"
        elif alt_ft < 1800:
            u.flight_phase = "TAKEOFF / 爬升1"
        elif alt_ft < 2000:
            u.flight_phase = "TAKEOFF / 爬升2"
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
