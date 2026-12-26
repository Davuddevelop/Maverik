"""Tests for the merged additions: MSP/Betaflight sink, forward channel,
dummy bench detector, and the telemetry/override bus.

Run:  pytest -v test_merged.py
"""
import struct

import numpy as np
import pytest

from telemetry import Override, Telemetry, TelemetrySlot
from vision_tracker import DummyDetector, VisionMeasurement
from visual_servo import (MspSink, ServoConfig, ServoController, ServoOutput,
                          ServoState)


def meas(t, ex, ey=0.0):
    return VisionMeasurement(timestamp=t, error_x=ex, confidence=0.9,
                             class_name="obj", error_y=ey)


# ---------------------------------------------------------------------------
# MSP sink (Betaflight)
# ---------------------------------------------------------------------------
def test_msp_frame_checksum():
    sink = MspSink.__new__(MspSink)  # bypass serial open
    payload = struct.pack("<8H", *([1500] * 8))
    frame = sink._frame(MspSink.MSP_SET_RAW_RC, payload)
    assert frame[:3] == b"$M<"
    assert frame[3] == len(payload)
    assert frame[4] == MspSink.MSP_SET_RAW_RC
    cs = frame[3] ^ frame[4]
    for b in payload:
        cs ^= b
    assert frame[-1] == cs
    assert frame[5:-1] == payload


def test_msp_send_maps_yaw_and_forward_to_pwm():
    sink = MspSink.__new__(MspSink)
    sink.cfg = ServoConfig(enable_forward=True)

    class FakeSer:
        def __init__(self):
            self.written = []

        def write(self, b):
            self.written.append(b)

    sink.ser = FakeSer()
    out = ServoOutput(ServoState.TRACKING, 30.0, False, 0.2, 0.0, fwd_m_s=0.25)
    assert sink.send(out) is True
    ch = struct.unpack("<8H", sink.ser.written[0][5:-1])
    assert ch[3] == 1700          # yaw: 1500 + (30/60)*400
    assert ch[1] == 1300          # pitch: 1500 - (0.25/0.5)*400 (forward = nose down)
    assert ch[0] == 1500          # roll level
    assert ch[2] == 1500          # throttle bench default


def test_msp_send_survives_serial_failure():
    sink = MspSink.__new__(MspSink)
    sink.cfg = ServoConfig()

    class DeadSer:
        def write(self, b):
            raise OSError("unplugged")

    sink.ser = DeadSer()
    out = ServoOutput(ServoState.TRACKING, 10.0, False, 0.1, 0.0)
    assert sink.send(out) is False  # must not raise


# ---------------------------------------------------------------------------
# Forward channel
# ---------------------------------------------------------------------------
def test_forward_disabled_by_default():
    c = ServoController(ServoConfig(), t_start=0.0)
    out = c.step(0.0, meas(0.0, 0.0, ey=-0.5))
    assert out.fwd_m_s == 0.0


def test_forward_sign_and_clamp():
    cfg = ServoConfig(enable_forward=True)
    c = ServoController(cfg, t_start=0.0)
    out = c.step(0.0, meas(0.0, 0.0, ey=-0.5))   # target above center -> forward
    assert out.state is ServoState.TRACKING
    assert out.fwd_m_s > 0.0
    out2 = c.step(0.02, meas(0.02, 0.0, ey=-1.0))
    assert out2.fwd_m_s <= cfg.max_fwd_m_s + 1e-9


def test_forward_zero_in_failsafe():
    cfg = ServoConfig(enable_forward=True)
    c = ServoController(cfg, t_start=0.0)
    c.step(0.0, meas(0.0, 0.0, ey=-0.5))
    out = c.step(10.0, meas(0.0, 0.0, ey=-0.5))  # stale -> FAILSAFE
    assert out.state is ServoState.FAILSAFE
    assert out.fwd_m_s == 0.0


# ---------------------------------------------------------------------------
# Dummy bench detector
# ---------------------------------------------------------------------------
def test_dummy_detector_returns_a_box():
    d = DummyDetector()
    dets = d.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    assert len(dets) == 1
    assert dets[0].class_name == "dummy"
    assert dets[0].box_xyxy.shape == (4,)


# ---------------------------------------------------------------------------
# Telemetry + override bus
# ---------------------------------------------------------------------------
def test_override_engage_release():
    o = Override()
    assert not o.engaged
    o.engage()
    assert o.engaged
    o.release()
    assert not o.engaged


def test_telemetry_json_sanitizes_infinity():
    import json
    import math
    t = Telemetry(t=0.0, state="FAILSAFE", yaw_rate_deg_s=0.0, fwd_m_s=0.0,
                  error_x=None, error_y=None, age=math.inf, vision_fps=0.0,
                  ctrl_hz=48.0, link_ok=True, override=True)
    d = t.to_json()
    assert d["age"] is None
    json.dumps(d, allow_nan=False)  # must be strict-JSON serializable


def test_telemetry_slot_latest_value():
    slot = TelemetrySlot()
    assert slot.get() is None
    t = Telemetry(t=0.0, state="TRACKING", yaw_rate_deg_s=1.0, fwd_m_s=0.0,
                  error_x=0.0, error_y=0.0, age=0.0, vision_fps=30.0,
                  ctrl_hz=48.0, link_ok=True, override=False)
    slot.update(t)
    assert slot.get().state == "TRACKING"
    assert slot.get().to_json()["ctrl_hz"] == 48.0
