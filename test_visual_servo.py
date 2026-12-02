"""
Tests for visual_servo.py: filter math, state machine, loop timing, MAVLink.

Run:  pytest -v test_visual_servo.py
No camera or YOLO needed: the vision thread is replaced by writing
VisionMeasurement objects into SharedDetection directly, with a fake clock.
"""

import math
import socket
import threading
import time

import numpy as np
import pytest

from vision_tracker import SharedDetection, VisionMeasurement
from visual_servo import (
    AlphaBetaFilter,
    ControlThread,
    MavlinkSink,
    ServoConfig,
    ServoController,
    ServoOutput,
    ServoState,
    classify_age,
)

CFG = ServoConfig()
VISION_DT = 1 / 13  # ~13 FPS
CTRL_DT = 1 / 48


def meas(t, e):
    return VisionMeasurement(timestamp=t, error_x=e, confidence=0.9, class_name="obj")


# --------------------------------------------------------------------------
# Alpha-beta filter
# --------------------------------------------------------------------------
def test_filter_tracks_a_ramp_with_no_steady_state_lag():
    # Target drifting across the image at a constant rate. A plain EMA lags
    # a ramp forever; the alpha-beta filter's velocity state removes the lag.
    f = AlphaBetaFilter(CFG.alpha, CFG.beta)
    ema, rate = 0.0, 0.3  # error units per second
    for k in range(60):
        t = k * VISION_DT
        z = -0.5 + rate * t
        f.update(z, t)
        ema = 0.5 * ema + 0.5 * z if k else z
    assert f.x == pytest.approx(z, abs=1e-3)
    assert f.v == pytest.approx(rate, rel=1e-2)
    assert abs(ema - z) > 0.02  # EMA with the same alpha lags noticeably
    # Prediction between frames: extrapolate half a frame ahead.
    assert f.predict(t + VISION_DT / 2) == pytest.approx(z + rate * VISION_DT / 2, abs=1e-3)


def test_filter_reduces_noise():
    rng = np.random.default_rng(0)
    f = AlphaBetaFilter(CFG.alpha, CFG.beta)
    raw, est = [], []
    for k in range(400):
        z = 0.2 + rng.normal(0, 0.05)
        f.update(z, k * VISION_DT)
        if k > 20:
            raw.append(z)
            est.append(f.x)
    assert np.std(est) < 0.8 * np.std(raw)


def test_filter_ignores_duplicate_and_out_of_order_measurements():
    f = AlphaBetaFilter(0.5, 0.1)
    f.update(0.0, 1.0)
    f.update(0.5, 1.1)
    x, v = f.x, f.v
    f.update(0.9, 1.1)   # same timestamp
    f.update(0.9, 1.05)  # older
    assert (f.x, f.v) == (x, v)


def test_unstable_gains_are_rejected():
    with pytest.raises(ValueError):
        ServoConfig(alpha=0.9, beta=2.5)


# --------------------------------------------------------------------------
# State machine
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "age,state",
    [(0.0, ServoState.TRACKING), (0.199, ServoState.TRACKING),
     (0.2, ServoState.COASTING), (0.499, ServoState.COASTING),
     (0.5, ServoState.SEARCHING), (4.99, ServoState.SEARCHING),
     (5.0, ServoState.FAILSAFE), (100.0, ServoState.FAILSAFE)],
)
def test_classify_age_boundaries(age, state):
    assert classify_age(age, CFG) is state


def run_timeline(ctrl, shared, t0, t1, detect_until=None, error=0.3):
    """Simulate both loops on a fake clock. Returns [(t, ServoOutput)]."""
    out, t, next_vision = [], t0, t0
    while t < t1:
        if detect_until is not None and t < detect_until and t >= next_vision:
            shared.update(meas(t, error))
            next_vision += VISION_DT
        out.append((t, ctrl.step(t, shared.get())))
        t += CTRL_DT
    return out


def test_startup_without_target_searches_then_failsafes():
    ctrl, shared = ServoController(CFG, t_start=0.0), SharedDetection()
    trace = run_timeline(ctrl, shared, 0.0, 6.0)
    states = {o.state for t, o in trace if t < 4.9}
    assert states == {ServoState.SEARCHING}  # never TRACKING with no target
    assert trace[-1][1].state is ServoState.FAILSAFE and trace[-1][1].hover


def test_full_loss_sequence_and_commands():
    ctrl, shared = ServoController(CFG, t_start=0.0), SharedDetection()
    trace = run_timeline(ctrl, shared, 0.0, 7.0, detect_until=1.0, error=0.3)
    last_det = max(m for m in np.arange(0, 1.0, VISION_DT))

    def at(t):
        return min(trace, key=lambda p: abs(p[0] - t))[1]

    tracking = at(0.9)
    assert tracking.state is ServoState.TRACKING
    # error 0.3 with 80 deg FOV -> atan(0.3 * tan 40deg) = 14.1 deg -> * kp 1.5
    expected = CFG.kp * math.degrees(math.atan(0.3 * math.tan(math.radians(40))))
    assert tracking.yaw_rate_deg_s == pytest.approx(expected, rel=1e-3)
    assert tracking.yaw_rate_deg_s > 0  # target right -> turn right

    coast = at(last_det + 0.35)
    assert coast.state is ServoState.COASTING
    assert coast.yaw_rate_deg_s == pytest.approx(ctrl.last_track_cmd)  # held

    search = at(last_det + 2.0)
    assert search.state is ServoState.SEARCHING
    assert search.yaw_rate_deg_s == CFG.search_rate_deg_s  # toward last-seen side (+)

    fail = at(last_det + 5.5)
    assert fail.state is ServoState.FAILSAFE and fail.yaw_rate_deg_s == 0 and fail.hover


def test_search_turns_toward_last_seen_side():
    ctrl, shared = ServoController(CFG, t_start=0.0), SharedDetection()
    trace = run_timeline(ctrl, shared, 0.0, 2.0, detect_until=0.5, error=-0.4)
    assert trace[-1][1].state is ServoState.SEARCHING
    assert trace[-1][1].yaw_rate_deg_s == -CFG.search_rate_deg_s


def test_reacquire_after_search_resets_filter():
    ctrl, shared = ServoController(CFG, t_start=0.0), SharedDetection()
    run_timeline(ctrl, shared, 0.0, 2.0, detect_until=0.5, error=-0.4)
    out = ctrl.step(2.0, meas(2.0, 0.5))
    assert out.state is ServoState.TRACKING
    # Fresh filter: estimate equals the new measurement, no stale velocity.
    assert out.error_est == pytest.approx(0.5) and ctrl.filter.v == 0.0


def test_failsafe_latch():
    cfg = ServoConfig(failsafe_latch=True)
    ctrl, shared = ServoController(cfg, t_start=0.0), SharedDetection()
    run_timeline(ctrl, shared, 0.0, 6.0)
    assert ctrl.step(6.0, meas(6.0, 0.1)).state is ServoState.FAILSAFE


def test_yaw_rate_is_saturated():
    cfg = ServoConfig(kp=10.0)
    ctrl = ServoController(cfg, t_start=0.0)
    assert ctrl.step(0.0, meas(0.0, 1.0)).yaw_rate_deg_s == cfg.max_yaw_rate_deg_s


# --------------------------------------------------------------------------
# Control thread: real timing
# --------------------------------------------------------------------------
class RecordingSink:
    def __init__(self, fail=False):
        self.outputs, self.fail = [], fail

    def send(self, out):
        self.outputs.append(out)
        if self.fail:
            raise OSError("serial port vanished")
        return True

    def close(self):
        pass


def run_control_thread(sink, seconds):
    stop = threading.Event()
    th = ControlThread(ServoController(CFG, time.monotonic()), SharedDetection(), sink, stop)
    th.start()
    time.sleep(seconds)
    stop.set()
    th.join(timeout=1)
    return th


def test_control_loop_runs_at_48hz():
    th = run_control_thread(RecordingSink(), 2.0)
    assert 47.0 < th.achieved_hz < 49.0, th.achieved_hz
    assert th.max_lateness < 0.010  # never more than 10 ms behind schedule


def test_control_loop_survives_a_raising_sink_and_sends_stop_on_exit():
    sink = RecordingSink(fail=True)
    th = run_control_thread(sink, 0.5)
    assert th.iterations > 20  # kept running despite every send raising
    last = sink.outputs[-1]
    assert last.yaw_rate_deg_s == 0.0 and last.hover


# --------------------------------------------------------------------------
# MAVLink: real pymavlink over localhost UDP with a fake autopilot
# --------------------------------------------------------------------------
pymavlink = pytest.importorskip("pymavlink")


def free_udp_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class FakeAutopilot(threading.Thread):
    """Sends heartbeats like a flight controller and records setpoints."""

    def __init__(self, port):
        super().__init__(daemon=True)
        from pymavlink import mavutil

        self.conn = mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}", source_system=1, source_component=1)
        self.setpoints, self.beating, self.stop = [], True, threading.Event()

    def run(self):
        from pymavlink.dialects.v20 import common as mav

        last_hb = 0.0
        while not self.stop.is_set():
            if self.beating and time.monotonic() - last_hb > 0.1:
                self.conn.mav.heartbeat_send(mav.MAV_TYPE_QUADROTOR, mav.MAV_AUTOPILOT_ARDUPILOTMEGA, 0, 0, 0)
                last_hb = time.monotonic()
            msg = self.conn.recv_match(type="SET_POSITION_TARGET_LOCAL_NED", blocking=True, timeout=0.02)
            if msg is not None:
                self.setpoints.append(msg)


def wait_for(cond, timeout):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_mavlink_sends_yaw_rate_and_recovers_from_link_loss():
    port = free_udp_port()
    sink = MavlinkSink(f"udpin:127.0.0.1:{port}", heartbeat_timeout=0.5)
    ap = FakeAutopilot(port)
    ap.start()
    try:
        assert wait_for(lambda: sink._conn is not None, 6), "never connected"
        out = ServoOutput(ServoState.TRACKING, 30.0, False, 0.5, 0.0)
        assert wait_for(lambda: sink.send(out) and len(ap.setpoints) > 0, 3)
        sp = ap.setpoints[-1]
        assert sp.yaw_rate == pytest.approx(math.radians(30.0), rel=1e-5)
        assert (sp.vx, sp.vy, sp.vz) == (0, 0, 0)  # hold position

        # Autopilot goes silent -> sink must detect it, drop, and NOT raise.
        ap.beating = False
        assert wait_for(lambda: not sink.send(out), 3)
        assert sink._conn is None or not sink.send(out)

        # Heartbeats resume -> sink reconnects by itself.
        ap.beating = True
        assert wait_for(lambda: sink._conn is not None and sink.send(out), 10), "no reconnect"
    finally:
        ap.stop.set()
        sink.close()


def test_mavlink_send_exception_is_contained():
    port = free_udp_port()
    sink = MavlinkSink(f"udpin:127.0.0.1:{port}", heartbeat_timeout=5)
    ap = FakeAutopilot(port)
    ap.start()
    try:
        assert wait_for(lambda: sink._conn is not None, 6)

        def boom(*a, **k):
            raise OSError("write failed: device disconnected")

        sink._conn.mav.set_position_target_local_ned_send = boom
        assert sink.send(ServoOutput(ServoState.TRACKING, 10.0, False, 0.1, 0.0)) is False
    finally:
        ap.stop.set()
        sink.close()
