# -*- coding: utf-8 -*-
"""飞行阶段、文字遥测、无人机指令发送、EICAS 告警面板（MIL 风格外框）。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from mil_theme import CAS_ADVISORY, CAS_CAUTION, CAS_STATUS, CAS_WARNING, TEXT_SECOND, TEXT_TITLE


class CasLevel(Enum):
    WARNING = auto()
    CAUTION = auto()
    ADVISORY = auto()
    STATUS = auto()


@dataclass
class CasMessage:
    level: CasLevel
    text: str


def _mil_frame(title: str, inner: QWidget) -> QFrame:
    outer = QFrame()
    outer.setObjectName("MilPanel")
    lay = QVBoxLayout(outer)
    lay.setContentsMargins(6, 4, 6, 5)
    lay.setSpacing(3)
    t = QLabel(title)
    t.setStyleSheet(f"color: {TEXT_TITLE}; font-weight: 700; font-size: 10pt;")
    lay.addWidget(t)
    inner.setObjectName("MilInset")
    lay.addWidget(inner, stretch=1)
    return outer


class FlightPhasePanel(QWidget):
    """飞行阶段大字显示。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        inner = QFrame()
        inner.setObjectName("MilInset")
        il = QVBoxLayout(inner)
        il.setContentsMargins(8, 4, 8, 4)
        self._subtitle = QLabel("FLIGHT PHASE / 飞行阶段")
        self._subtitle.setStyleSheet(f"color: {TEXT_SECOND}; font-size: 9pt;")
        self._value = QLabel("PRE-FLIGHT")
        self._value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._value.setFont(QFont("Consolas", 17, QFont.Weight.Bold))
        self._value.setStyleSheet("color: #e8f0e8; letter-spacing: 2px;")
        il.addWidget(self._subtitle)
        il.addWidget(self._value, stretch=1)

        box = _mil_frame("FLT PHASE", inner)
        ml = QVBoxLayout(self)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(box)

    def set_phase(self, phase: str) -> None:
        self._value.setText(phase.upper())


class TelemetryPanel(QWidget):
    """等宽文字遥测。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)
        self._text.setMaximumBlockCount(80)
        self._text.setPlainText("TELEMETRY STALE\n")

        box = _mil_frame("TELEM / 遥测", self._text)
        ml = QVBoxLayout(self)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(box)

    def set_body(self, s: str) -> None:
        self._text.setPlainText(s)
        sb = self._text.verticalScrollBar()
        sb.setValue(sb.maximum())


class CommandSendPanel(QWidget):
    """常用地面站指令按钮 + 发送记录。"""

    command_sent = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(200)
        self._log.setPlaceholderText("CMD LOG / 指令回执与记录…")
        self._log.setMaximumHeight(68)
        self._log.setMinimumHeight(44)

        grid = QWidget()
        gl = QGridLayout(grid)
        gl.setSpacing(4)
        gl.setContentsMargins(0, 0, 0, 0)
        cmds = [
            ("ARM / 预位", "CMD ARM"),
            ("DISARM / 锁定", "CMD DISARM"),
            ("TAKEOFF / 起飞", "CMD TAKEOFF"),
            ("LAND / 降落", "CMD LAND"),
            ("RTL / 返航", "CMD RTL"),
            ("HOLD / 位置保持", "CMD HOLD"),
            ("MISSION / 航线", "CMD MISSION START"),
            ("GOTO / 航点", "CMD GOTO NEXT"),
            ("SET_HOME", "CMD SET_HOME HERE"),
            ("REBOOT FC", "CMD REBOOT FC"),
        ]
        for i, (label, payload) in enumerate(cmds):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _, p=payload: self._emit_cmd(p))
            gl.addWidget(btn, i // 2, i % 2)

        danger = QPushButton("KILL / 急停")
        danger.setObjectName("MilDanger")
        danger.clicked.connect(lambda: self._emit_cmd("CMD KILL EMERGENCY"))
        gl.addWidget(danger, (len(cmds) + 1) // 2, 0, 1, 2)

        inner = QWidget()
        vl = QVBoxLayout(inner)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(4)
        vl.addWidget(self._log, 0)
        vl.addWidget(grid, stretch=1)

        box = _mil_frame("UPLINK / 指令发送", inner)
        ml = QVBoxLayout(self)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(box)

    def _emit_cmd(self, payload: str) -> None:
        self.append_log(f">> {payload}")
        self.command_sent.emit(payload)

    def append_log(self, line: str) -> None:
        self._log.appendPlainText(line)
        sb = self._log.verticalScrollBar()
        sb.setValue(sb.maximum())


class QuickCommandStrip(QWidget):
    """中间列底部 1/4 高度控制区：快捷指令（无独立日志，回报走右侧主面板）。"""

    command_sent = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        outer = QFrame()
        outer.setObjectName("MilPanel")
        ol = QVBoxLayout(outer)
        ol.setContentsMargins(6, 4, 6, 6)
        ol.setSpacing(6)

        cap = QLabel("CONTROL / 控制（快捷）")
        cap.setStyleSheet(f"color: {TEXT_TITLE}; font-weight: 700; font-size: 10pt;")
        ol.addWidget(cap)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        quick1 = [
            ("ARM", "CMD ARM"),
            ("DISARM", "CMD DISARM"),
            ("TKOF", "CMD TAKEOFF"),
            ("LAND", "CMD LAND"),
        ]
        for label, payload in quick1:
            b = QPushButton(label)
            b.setStyleSheet("min-height: 28px; padding: 4px 8px; font-size: 9pt;")
            b.clicked.connect(lambda _, p=payload: self.command_sent.emit(p))
            row1.addWidget(b, stretch=1)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        quick2 = [
            ("RTL", "CMD RTL"),
            ("HOLD", "CMD HOLD"),
            ("MISSION", "CMD MISSION START"),
            ("GOTO", "CMD GOTO NEXT"),
        ]
        for label, payload in quick2:
            b = QPushButton(label)
            b.setStyleSheet("min-height: 28px; padding: 4px 8px; font-size: 9pt;")
            b.clicked.connect(lambda _, p=payload: self.command_sent.emit(p))
            row2.addWidget(b, stretch=1)

        kill = QPushButton("KILL / 急停")
        kill.setObjectName("MilDanger")
        kill.setStyleSheet("min-height: 28px; padding: 4px 8px; font-size: 9pt;")
        kill.clicked.connect(lambda: self.command_sent.emit("CMD KILL EMERGENCY"))

        ol.addLayout(row1)
        ol.addLayout(row2)
        ol.addWidget(kill)
        ol.addStretch(1)

        ml = QVBoxLayout(self)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(outer)


class EicasPanel(QWidget):
    """发动机指示与机组告警风格列表（简化为 CAS 文本）。"""

    def __init__(self, parent: Optional[QWidget] = None, *, compact: bool = False):
        super().__init__(parent)
        self._compact = compact
        self._list = QListWidget()
        self._list.setSpacing(1 if compact else 2)
        self._list.setAlternatingRowColors(False)
        self._list.setFont(QFont("Consolas", 9 if compact else 11))

        inner = QFrame()
        inner.setObjectName("MilInset")
        il = QVBoxLayout(inner)
        il.setContentsMargins(3 if compact else 4, 2 if compact else 4, 3 if compact else 4, 2 if compact else 4)
        if not compact:
            hint = QLabel("EICAS / CAS — W=告警  C=注意  A=提示  S=状态")
            hint.setStyleSheet(f"color: {TEXT_SECOND}; font-size: 9pt;")
            il.addWidget(hint)
        il.addWidget(self._list, stretch=1)

        box = _mil_frame("EICAS / CAS" if compact else "EICAS / 机组告警", inner)
        ml = QVBoxLayout(self)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(box)

    def _color_for(self, level: CasLevel) -> QColor:
        if level is CasLevel.WARNING:
            return QColor(CAS_WARNING)
        if level is CasLevel.CAUTION:
            return QColor(CAS_CAUTION)
        if level is CasLevel.ADVISORY:
            return QColor(CAS_ADVISORY)
        return QColor(CAS_STATUS)

    def _prefix(self, level: CasLevel) -> str:
        if level is CasLevel.WARNING:
            return "W"
        if level is CasLevel.CAUTION:
            return "C"
        if level is CasLevel.ADVISORY:
            return "A"
        return "S"

    def set_messages(self, items: list[CasMessage]) -> None:
        self._list.clear()
        for m in items:
            pref = self._prefix(m.level)
            it = QListWidgetItem(f"  [{pref}]  {m.text}")
            it.setForeground(self._color_for(m.level))
            self._list.addItem(it)


class DualEnginePanel(QWidget):
    """双发涡轮发动机主参数（N1/N2/EGT/FF/OIL），布局对称，超限着色。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        inner = QFrame()
        inner.setObjectName("MilInset")
        gl = QGridLayout(inner)
        gl.setContentsMargins(6, 4, 6, 4)
        gl.setHorizontalSpacing(10)
        gl.setVerticalSpacing(4)

        font_val = QFont("Consolas", 11, QFont.Weight.Bold)
        font_lbl = QFont("Consolas", 9)

        def mk_lbl(txt: str) -> QLabel:
            lb = QLabel(txt)
            lb.setFont(font_lbl)
            lb.setStyleSheet(f"color: {TEXT_SECOND};")
            return lb

        gl.addWidget(mk_lbl(""), 0, 0)
        e1h = QLabel("ENG 1")
        e1h.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        e1h.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e1h.setStyleSheet("color: #9cc8a8;")
        gl.addWidget(e1h, 0, 1)
        e2h = QLabel("ENG 2")
        e2h.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        e2h.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e2h.setStyleSheet("color: #9cc8a8;")
        gl.addWidget(e2h, 0, 2)

        self._vals: dict[str, tuple[QLabel, QLabel]] = {}
        rows = [
            ("N1 %", "n1"),
            ("N2 %", "n2"),
            ("EGT °C", "egt"),
            ("FF kg/h", "ff"),
            ("OIL PSI", "oil"),
        ]
        for r, (name, key) in enumerate(rows, start=1):
            gl.addWidget(mk_lbl(name), r, 0)
            v1 = QLabel("—")
            v1.setFont(font_val)
            v1.setAlignment(Qt.AlignmentFlag.AlignCenter)
            v2 = QLabel("—")
            v2.setFont(font_val)
            v2.setAlignment(Qt.AlignmentFlag.AlignCenter)
            gl.addWidget(v1, r, 1)
            gl.addWidget(v2, r, 2)
            self._vals[key] = (v1, v2)

        box = _mil_frame("ENGINE IND / 发动机指示", inner)
        ml = QVBoxLayout(self)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(box)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

    def _egt_style(self, egt: float) -> str:
        if egt >= 920:
            return "color: #ff4040;"
        if egt >= 850:
            return "color: #f0c020;"
        return "color: #d8e8d8;"

    def set_engine_values(
        self,
        n1_1: float,
        n1_2: float,
        n2_1: float,
        n2_2: float,
        egt_1: float,
        egt_2: float,
        ff_1: float,
        ff_2: float,
        oil_1: float,
        oil_2: float,
    ) -> None:
        n1a, n1b = self._vals["n1"]
        n2a, n2b = self._vals["n2"]
        eg1, eg2 = self._vals["egt"]
        f1, f2 = self._vals["ff"]
        o1, o2 = self._vals["oil"]

        n1a.setText(f"{n1_1:5.1f}")
        n1b.setText(f"{n1_2:5.1f}")
        n1a.setStyleSheet("color: #e8f0e8;")
        n1b.setStyleSheet("color: #e8f0e8;")

        n2a.setText(f"{n2_1:5.1f}")
        n2b.setText(f"{n2_2:5.1f}")
        n2a.setStyleSheet("color: #e8f0e8;")
        n2b.setStyleSheet("color: #e8f0e8;")

        eg1.setText(f"{egt_1:5.0f}")
        eg2.setText(f"{egt_2:5.0f}")
        eg1.setStyleSheet(self._egt_style(egt_1))
        eg2.setStyleSheet(self._egt_style(egt_2))

        f1.setText(f"{ff_1:5.0f}")
        f2.setText(f"{ff_2:5.0f}")
        f1.setStyleSheet("color: #c8e0d0;")
        f2.setStyleSheet("color: #c8e0d0;")

        o1.setText(f"{oil_1:5.1f}")
        o2.setText(f"{oil_2:5.1f}")
        o1.setStyleSheet("color: #b8d0c8;")
        o2.setStyleSheet("color: #b8d0c8;")


class TrendDoubleStrip(QWidget):
    """双发同参趋势条（ENG1 青 / ENG2 琥珀），用于 N1/N2/EGT/FF 等。"""

    def __init__(self, title: str, ymin: float, ymax: float, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._title = title
        self._ymin = ymin
        self._ymax = ymax
        self._d1: deque[float] = deque(maxlen=180)
        self._d2: deque[float] = deque(maxlen=180)
        self.setMinimumHeight(44)
        self.setMaximumHeight(56)

    def push(self, v1: float, v2: float) -> None:
        self._d1.append(float(v1))
        self._d2.append(float(v2))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(self.rect(), QColor(5, 8, 6))

        margin_top = 13
        plot = QRectF(3.0, float(margin_top), float(w - 6), float(h - margin_top - 3))
        painter.setPen(QPen(QColor(45, 65, 52), 1))
        painter.drawRect(plot)
        for i in range(1, 4):
            y = plot.top() + plot.height() * i / 4.0
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

        span = max(self._ymax - self._ymin, 1e-6)

        def draw_series(d: deque[float], col: QColor) -> None:
            if len(d) < 2:
                return
            arr = list(d)
            n = len(arr)
            pts: list[QPointF] = []
            for i, val in enumerate(arr):
                x = plot.left() + plot.width() * (i / (n - 1))
                t = (float(val) - self._ymin) / span
                t = max(0.0, min(1.0, t))
                y = plot.bottom() - t * plot.height()
                pts.append(QPointF(x, y))
            painter.setPen(QPen(col, 1.8))
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])

        draw_series(self._d1, QColor(0x50, 0xc8, 0xe8))
        draw_series(self._d2, QColor(0xd8, 0xa8, 0x48))

        painter.setPen(QColor(150, 170, 150))
        painter.setFont(QFont("Consolas", 8))
        painter.drawText(5, 11, self._title)
        painter.drawText(int(plot.right() - 92), 11, f"{self._ymin:.0f}–{self._ymax:.0f}")


class ValveTile(QFrame):
    """活门/关断阀状态：OPEN=通（亮绿），CLSD=断（熄灭+灰字），符合常见 OPEN/CLSD 习惯。"""

    def __init__(self, caption: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 4)
        lay.setSpacing(2)
        self._cap = QLabel(caption)
        self._cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cap.setFont(QFont("Consolas", 7, QFont.Weight.DemiBold))
        self._cap.setStyleSheet(f"color: {TEXT_SECOND};")
        self._ind = QLabel()
        self._ind.setFixedSize(20, 20)
        self._ind.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._st = QLabel("CLSD")
        self._st.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._st.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        lay.addWidget(self._cap)
        lay.addWidget(self._ind, alignment=Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self._st)
        self.set_open(False)

    def set_open(self, open_: bool) -> None:
        if open_:
            self._ind.setStyleSheet(
                "background-color: #28b048; border-radius: 10px; border: 2px solid #6ae080;"
            )
            self._st.setText("OPEN")
            self._st.setStyleSheet("color: #b8f0c8;")
        else:
            self._ind.setStyleSheet(
                "background-color: #101814; border-radius: 10px; border: 2px solid #3a4a3a;"
            )
            self._st.setText("CLSD")
            self._st.setStyleSheet("color: #5a6058;")


class ValveAnnunciatorPanel(QWidget):
    """引气 / 起动空气 / 燃油关断 / HPSOV 等简图，类驾驶舱 SOV 排布。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        inner = QFrame()
        inner.setObjectName("MilInset")
        gl = QGridLayout(inner)
        gl.setContentsMargins(4, 4, 4, 4)
        gl.setHorizontalSpacing(4)
        gl.setVerticalSpacing(4)

        specs = [
            ("bleed1", "BLEED 1\nLCV"),
            ("bleed2", "BLEED 2\nLCV"),
            ("start_air", "START\nAIR"),
            ("fuel1", "FUEL\nSOV 1"),
            ("fuel2", "FUEL\nSOV 2"),
            ("hpsov1", "HPSOV\n1"),
            ("hpsov2", "HPSOV\n2"),
            ("ign", "IGN\nARM"),
        ]
        self._tiles: dict[str, ValveTile] = {}
        for i, (key, cap) in enumerate(specs):
            t = ValveTile(cap)
            self._tiles[key] = t
            gl.addWidget(t, i // 4, i % 4)

        box = _mil_frame("VALVES / 活门与关断", inner)
        ml = QVBoxLayout(self)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(box)

    def set_from_uas(self, u) -> None:
        self._tiles["bleed1"].set_open(bool(getattr(u, "valve_bleed_1", False)))
        self._tiles["bleed2"].set_open(bool(getattr(u, "valve_bleed_2", False)))
        self._tiles["start_air"].set_open(bool(getattr(u, "valve_start_air", False)))
        self._tiles["fuel1"].set_open(bool(getattr(u, "valve_fuel_sov_1", False)))
        self._tiles["fuel2"].set_open(bool(getattr(u, "valve_fuel_sov_2", False)))
        self._tiles["hpsov1"].set_open(bool(getattr(u, "valve_hpsov_1", False)))
        self._tiles["hpsov2"].set_open(bool(getattr(u, "valve_hpsov_2", False)))
        self._tiles["ign"].set_open(bool(getattr(u, "valve_ign_arm", False)))


class EngineLeftStack(QWidget):
    """左下发动机综合：数字主参 + 趋势条 + 活门 OPEN/CLSD。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self._digits = DualEnginePanel()
        lay.addWidget(self._digits, 0)

        sub = QLabel("TREND / 趋势 (ENG1 青 · ENG2 琥珀)")
        sub.setFont(QFont("Consolas", 8, QFont.Weight.DemiBold))
        sub.setStyleSheet(f"color: {TEXT_SECOND};")
        lay.addWidget(sub)

        trends = QWidget()
        tv = QVBoxLayout(trends)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(3)
        self._tr_n1 = TrendDoubleStrip("N1 %", 45.0, 105.0)
        self._tr_n2 = TrendDoubleStrip("N2 %", 88.0, 102.0)
        self._tr_egt = TrendDoubleStrip("EGT °C", 420.0, 980.0)
        self._tr_ff = TrendDoubleStrip("FF kg/h", 250.0, 2200.0)
        for tr in (self._tr_n1, self._tr_n2, self._tr_egt, self._tr_ff):
            tv.addWidget(tr)
        lay.addWidget(trends)

        self._valves = ValveAnnunciatorPanel()
        lay.addWidget(self._valves, 0)

    def update_full(self, u) -> None:
        self._digits.set_engine_values(
            float(u.eng1_n1),
            float(u.eng2_n1),
            float(u.eng1_n2),
            float(u.eng2_n2),
            float(u.eng1_egt),
            float(u.eng2_egt),
            float(u.eng1_ff),
            float(u.eng2_ff),
            float(u.eng1_oil),
            float(u.eng2_oil),
        )
        self._tr_n1.push(float(u.eng1_n1), float(u.eng2_n1))
        self._tr_n2.push(float(u.eng1_n2), float(u.eng2_n2))
        self._tr_egt.push(float(u.eng1_egt), float(u.eng2_egt))
        self._tr_ff.push(float(u.eng1_ff), float(u.eng2_ff))
        self._valves.set_from_uas(u)
