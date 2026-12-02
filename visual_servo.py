"""
Visual servoing: steer the drone's yaw to keep a detected object centered.

Architecture (two threads, decoupled by a "latest value" slot):

    VisionThread (~13 FPS, vision_tracker.py)          ControlThread (48 Hz, this file)
    -----------------------------------------          -----------------------------------
    camera -> YOLO -> error_x  --SharedDetection-->    read latest measurement
                     (timestamped)                     alpha-beta filter (predict between frames)
                                                       state machine (TRACKING/COASTING/...)
                                                       P-controller -> yaw_rate_cmd
                                                       -> CommandSink (MAVLink or console)

Why decouple? The flight controller wants a smooth, steady stream of
setpoints. If the control loop ran inside the vision loop, commands would
arrive at a jittery ~13 Hz and stop entirely whenever YOLO stalls. Here the
control loop always runs at 48 Hz, and the vision is just an asynchronous
sensor whose *age* the controller reasons about explicitly.

Usage:
    python visual_servo.py --source 0                              # dry run: print commands
    python visual_servo.py --source 0 --mavlink udpin:0.0.0.0:14550  # SITL
    python visual_servo.py --source 0 --mavlink /dev/ttyAMA0 --baud 921600

Sign conventions (end to end):
    error_x > 0           target is RIGHT of image center
    yaw_rate_cmd > 0      turn RIGHT (clockwise seen from above), which is
                          also positive yaw rate in MAVLink's NED frame.
    So a positive error produces a positive command: turn toward the target.
"""

from __future__ import annotations

import argparse
import logging
import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from vision_tracker import SharedDetection, VisionMeasurement

log = logging.getLogger("servo")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ServoConfig:
    ctrl_hz: float = 48.0
    hfov_deg: float = 80.0             # camera horizontal field of view

    # P-controller: yaw_rate [deg/s] = kp [1/s] * bearing_error [deg].
    # kp is a bandwidth: the heading error decays like exp(-kp * t), so
    # kp = 1.5 -> time constant ~0.67 s. Keep kp well below 1/latency
    # (vision latency ~0.1-0.15 s here) or the loop will oscillate.
    kp: float = 1.5
    max_yaw_rate_deg_s: float = 60.0

    # Alpha-beta filter gains. beta=None -> use the critically damped value
    # beta = alpha^2 / (2 - alpha)  (fastest response without overshoot).
    alpha: float = 0.5
    beta: float | None = None

    # State machine thresholds: age of the latest detection [s].
    tracking_timeout: float = 0.2
    coasting_timeout: float = 0.5
    failsafe_timeout: float = 5.0

    search_rate_deg_s: float = 20.0
    # If True, FAILSAFE is latched: a new detection does NOT resume tracking,
    # an operator must restart. False follows the time-based spec literally.
    failsafe_latch: bool = False

    def __post_init__(self) -> None:
        if self.beta is None:
            self.beta = self.alpha**2 / (2.0 - self.alpha)
        # Stability region of the alpha-beta filter (Jury criterion):
        #   0 < alpha < 1,  0 < beta < 2,  4 - 2*alpha - beta > 0
        if not (0 < self.alpha < 1 and 0 < self.beta < 2 and 4 - 2 * self.alpha - self.beta > 0):
            raise ValueError(f"unstable alpha-beta gains: alpha={self.alpha}, beta={self.beta}")
        if not (0 < self.tracking_timeout < self.coasting_timeout < self.failsafe_timeout):
            raise ValueError("timeouts must satisfy 0 < tracking < coasting < failsafe")


# ---------------------------------------------------------------------------
# Alpha-beta filter
# ---------------------------------------------------------------------------
class AlphaBetaFilter:
    """
    Tracks a 1-D signal x (here: error_x) and its rate of change v, assuming
    v is roughly constant between measurements (constant-velocity model).

    Every measurement z at time t (dt since the previous one):

        PREDICT   x_pred = x + v * dt            where the model says x is now
        RESIDUAL  r      = z - x_pred            how wrong the prediction was
        CORRECT   x      = x_pred + alpha * r    trust the measurement by alpha
                  v      = v + (beta / dt) * r   a consistent residual means
                                                 our velocity is off

    alpha in (0, 1): 1 = trust the camera completely (no smoothing),
                     small = trust the model (smooth, but laggy).
    beta: how quickly the velocity estimate adapts. Dividing by dt turns a
          position residual into a velocity correction.

    It's a steady-state Kalman filter with fixed gains: no covariance
    bookkeeping, two multiplies per update, and two intuitive knobs.

    Between measurements we don't change the state; we just EXTRAPOLATE:
        x(t) = x + v * (t - t_last)
    That's how the 48 Hz loop gets a fresh estimate even though the camera
    updates at ~13 Hz, and it also compensates for vision latency (the
    measurement is stamped with capture time, and we extrapolate to "now").

    Caveat: error_x is measured in the CAMERA frame, which rotates as the
    drone yaws. So v includes our own turning, not just target motion.
    Using the drone's yaw from telemetry to filter the target's bearing in
    the WORLD frame is the natural next step.
    """

    def __init__(self, alpha: float, beta: float):
        self.alpha, self.beta = alpha, beta
        self.x: float | None = None
        self.v = 0.0
        self.t = 0.0

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def reset(self, z: float, t: float) -> None:
        # Fresh start: trust the first measurement, assume no motion.
        self.x, self.v, self.t = z, 0.0, t

    def update(self, z: float, t: float) -> None:
        if self.x is None:
            self.reset(z, t)
            return
        dt = t - self.t
        if dt <= 0:  # duplicate or out-of-order measurement: ignore
            return
        x_pred = self.x + self.v * dt
        r = z - x_pred
        self.x = x_pred + self.alpha * r
        self.v = self.v + (self.beta / dt) * r
        self.t = t

    def predict(self, t: float) -> float:
        assert self.x is not None, "predict() before any measurement"
        return self.x + self.v * (t - self.t)


# ---------------------------------------------------------------------------
# State machine + P-controller (pure logic: no threads, no I/O, no clock)
# ---------------------------------------------------------------------------
class ServoState(Enum):
    TRACKING = "TRACKING"
    COASTING = "COASTING"
    SEARCHING = "SEARCHING"
    FAILSAFE = "FAILSAFE"


@dataclass(frozen=True)
class ServoOutput:
    state: ServoState
    yaw_rate_deg_s: float      # commanded yaw rate (+ = right / clockwise)
    hover: bool                # True -> also command zero translational velocity (FAILSAFE)
    error_est: float | None    # filtered/predicted error_x (None if unknown)
    age: float                 # seconds since the last detection


def classify_age(age: float, cfg: ServoConfig) -> ServoState:
    """
    State transitions are a function of ONE variable: the age of the latest
    detection. That makes the machine trivial to reason about and test:

        age < 0.2 s           TRACKING   fresh data: close the loop on vision
        0.2 s <= age < 0.5 s  COASTING   a few frames dropped (motion blur, a
                                         missed detection): keep the last
                                         command, don't react to a blip
        0.5 s <= age < 5 s    SEARCHING  target is really gone: rotate to scan
        age >= 5 s            FAILSAFE   give up: hover and alert

    Any new detection drops the age back to ~0, so from every state the
    machine returns to TRACKING (unless failsafe_latch is set).
    """
    if age < cfg.tracking_timeout:
        return ServoState.TRACKING
    if age < cfg.coasting_timeout:
        return ServoState.COASTING
    if age < cfg.failsafe_timeout:
        return ServoState.SEARCHING
    return ServoState.FAILSAFE


class ServoController:
    def __init__(self, cfg: ServoConfig, t_start: float):
        self.cfg = cfg
        self.filter = AlphaBetaFilter(cfg.alpha, cfg.beta)
        # Before the first detection, measure age from startup, otherwise
        # age = infinity and we'd boot straight into FAILSAFE.
        self.t_start = t_start
        self.last_meas_t: float | None = None
        self.state = ServoState.SEARCHING
        self.last_track_cmd = 0.0
        self.search_dir = 1.0    # +1 right, -1 left: side the target was last seen
        self._tan_half_fov = math.tan(math.radians(cfg.hfov_deg) / 2.0)

    def error_to_bearing_deg(self, error_x: float) -> float:
        """
        Normalized image error -> bearing angle, via the pinhole model:
            pixel offset = f * tan(theta),  f = (W/2) / tan(HFOV/2)
            => error_x = tan(theta) / tan(HFOV/2)
            => theta   = atan(error_x * tan(HFOV/2))
        With HFOV = 80 deg, error_x = 1 (image edge) -> 40 deg.
        Controlling on the angle (not raw error_x) gives kp physical units
        [1/s], so the gains survive a camera or lens change.
        """
        return math.degrees(math.atan(error_x * self._tan_half_fov))

    def step(self, now: float, meas: VisionMeasurement | None) -> ServoOutput:
        cfg = self.cfg

        # 1) Ingest a NEW measurement (the slot keeps returning the same one
        #    between camera frames; compare timestamps to detect new ones).
        if meas is not None and meas.timestamp != self.last_meas_t:
            gap = math.inf if self.last_meas_t is None else meas.timestamp - self.last_meas_t
            if not self.filter.initialized or gap > cfg.coasting_timeout:
                # After losing the target, the old velocity estimate is
                # meaningless; re-initialize instead of blending with it.
                self.filter.reset(meas.error_x, meas.timestamp)
            else:
                self.filter.update(meas.error_x, meas.timestamp)
            self.last_meas_t = meas.timestamp

        # 2) Which state are we in?
        t_ref = self.last_meas_t if self.last_meas_t is not None else self.t_start
        age = now - t_ref
        new_state = classify_age(age, cfg)
        if self.last_meas_t is None and new_state in (ServoState.TRACKING, ServoState.COASTING):
            # Never seen a target: nothing to track or coast on. (Without
            # this, the first 0.2 s after boot would be "TRACKING" with an
            # empty filter.)
            new_state = ServoState.SEARCHING
        if cfg.failsafe_latch and self.state is ServoState.FAILSAFE:
            new_state = ServoState.FAILSAFE
        self._log_transition(new_state, age)
        self.state = new_state

        # 3) Command for that state.
        error_est = None
        hover = False
        if new_state is ServoState.TRACKING:
            # Predict where the target is NOW (between camera frames), clip to
            # the image, convert to an angle, apply the P-gain.
            error_est = max(-1.0, min(1.0, self.filter.predict(now)))
            cmd = cfg.kp * self.error_to_bearing_deg(error_est)
            cmd = max(-cfg.max_yaw_rate_deg_s, min(cfg.max_yaw_rate_deg_s, cmd))
            self.last_track_cmd = cmd
            if error_est != 0.0:
                self.search_dir = math.copysign(1.0, error_est)
        elif new_state is ServoState.COASTING:
            # Ignore the (stale) camera, hold the last command: the target
            # most likely is where we were already turning toward.
            cmd = self.last_track_cmd
        elif new_state is ServoState.SEARCHING:
            # P-controller output is discarded (it's based on stale data);
            # instead rotate slowly toward the side we last saw the target.
            cmd = self.search_dir * cfg.search_rate_deg_s
        else:  # FAILSAFE
            cmd = 0.0
            hover = True

        return ServoOutput(new_state, cmd, hover, error_est, age)

    def _log_transition(self, new_state: ServoState, age: float) -> None:
        if new_state is self.state:
            return
        msg = "%s -> %s (last detection %.2f s ago)"
        if new_state is ServoState.FAILSAFE:
            log.warning("FAILSAFE: no target for %.1f s, commanding HOVER", age)
        else:
            log.info(msg, self.state.value, new_state.value, age)


# ---------------------------------------------------------------------------
# Command outputs
# ---------------------------------------------------------------------------
class CommandSink(Protocol):
    def send(self, out: ServoOutput) -> bool: ...
    def close(self) -> None: ...


class ConsoleSink:
    """Dry run: print commands (throttled) instead of talking to a drone."""

    def __init__(self, print_hz: float = 4.0):
        self.min_interval = 1.0 / print_hz
        self._last = 0.0

    def send(self, out: ServoOutput) -> bool:
        now = time.monotonic()
        if now - self._last >= self.min_interval:
            self._last = now
            err = "  n/a " if out.error_est is None else f"{out.error_est:+.3f}"
            print(f"[{out.state.value:9s}] yaw_rate={out.yaw_rate_deg_s:+6.1f} deg/s  "
                  f"err={err}  age={out.age:5.2f}s{'  HOVER' if out.hover else ''}", flush=True)
        return True

    def close(self) -> None:
        pass


class MavlinkSink:
    """
    Sends SET_POSITION_TARGET_LOCAL_NED with zero velocity and a yaw-rate
    setpoint: "hold position, turn at this rate". Works in ArduPilot GUIDED
    and PX4 OFFBOARD (the vehicle must already be armed and in that mode).

    Robustness:
    * Every send is wrapped in try/except: a dropped serial link must never
      kill the control loop.
    * Reconnection runs in a background thread, because connecting blocks
      (waiting for a heartbeat) and the 48 Hz loop must not.
    * UDP sends "succeed" even when nobody is listening, so exceptions alone
      can't detect a dead link. We also watch the autopilot's HEARTBEAT.

    Bandwidth note: this message is ~65 bytes; at 48 Hz that's ~3 kB/s,
    about half of a 57600-baud serial link. Use 921600 baud on a
    companion-computer UART.
    """

    # Only use velocity (= 0, i.e. hold) and yaw_rate; ignore everything else.
    def __init__(self, url: str, baud: int = 921600, heartbeat_timeout: float = 3.0):
        from pymavlink import mavutil
        from pymavlink.dialects.v20 import common as mav

        self.mavutil, self.mav = mavutil, mav
        self.url, self.baud = url, baud
        self.heartbeat_timeout = heartbeat_timeout
        self.type_mask = (
            mav.POSITION_TARGET_TYPEMASK_X_IGNORE | mav.POSITION_TARGET_TYPEMASK_Y_IGNORE
            | mav.POSITION_TARGET_TYPEMASK_Z_IGNORE
            | mav.POSITION_TARGET_TYPEMASK_AX_IGNORE | mav.POSITION_TARGET_TYPEMASK_AY_IGNORE
            | mav.POSITION_TARGET_TYPEMASK_AZ_IGNORE
            | mav.POSITION_TARGET_TYPEMASK_YAW_IGNORE
        )
        self._conn = None
        self._lock = threading.Lock()
        self._connecting = False
        self._last_heartbeat = 0.0
        self._last_warn = 0.0
        self._t0 = time.monotonic()
        self._reconnect_async()

    # --- connection management -------------------------------------------
    def _reconnect_async(self) -> None:
        with self._lock:
            if self._connecting:
                return
            self._connecting = True
        threading.Thread(target=self._connect, name="MavlinkConnect", daemon=True).start()

    def _connect(self) -> None:
        try:
            conn = self.mavutil.mavlink_connection(
                self.url, baud=self.baud,
                source_system=255, source_component=self.mav.MAV_COMP_ID_ONBOARD_COMPUTER,
            )
            if conn.wait_heartbeat(timeout=5) is None:
                raise TimeoutError("no heartbeat from autopilot")
            log.info("MAVLink connected to system %d component %d",
                     conn.target_system, conn.target_component)
            with self._lock:
                self._conn = conn
                self._last_heartbeat = time.monotonic()
        except Exception as e:  # noqa: BLE001 -- any failure: retry later
            log.warning("MAVLink connect failed (%s); retrying in 2 s", e)
            time.sleep(2.0)
            with self._lock:
                self._connecting = False
            self._reconnect_async()
            return
        with self._lock:
            self._connecting = False

    def _drop(self, reason: str) -> None:
        with self._lock:
            conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        self._warn(f"MAVLink link lost ({reason}); reconnecting")
        self._reconnect_async()

    def _warn(self, msg: str) -> None:
        now = time.monotonic()
        if now - self._last_warn > 1.0:  # don't spam the console at 48 Hz
            log.warning(msg)
            self._last_warn = now

    # --- sending -----------------------------------------------------------
    def send(self, out: ServoOutput) -> bool:
        conn = self._conn
        if conn is None:
            self._warn("MAVLink not connected; command dropped")
            return False
        try:
            # Drain incoming messages without blocking, to track heartbeats.
            while (msg := conn.recv_match(type="HEARTBEAT", blocking=False)) is not None:
                if msg.get_srcSystem() == conn.target_system:
                    self._last_heartbeat = time.monotonic()
            if time.monotonic() - self._last_heartbeat > self.heartbeat_timeout:
                self._drop("no heartbeat")
                return False

            conn.mav.set_position_target_local_ned_send(
                int((time.monotonic() - self._t0) * 1000) & 0xFFFFFFFF,  # time_boot_ms
                conn.target_system, conn.target_component,
                self.mav.MAV_FRAME_LOCAL_NED,
                self.type_mask,
                0, 0, 0,            # position (ignored)
                0, 0, 0,            # velocity: zero -> hold position (also the FAILSAFE hover)
                0, 0, 0,            # acceleration (ignored)
                0,                  # yaw (ignored)
                math.radians(out.yaw_rate_deg_s),  # yaw_rate [rad/s], + = clockwise (NED)
            )
            return True
        except Exception as e:  # noqa: BLE001 -- serial unplugged, socket error, ...
            self._drop(f"{type(e).__name__}: {e}")
            return False

    def close(self) -> None:
        with self._lock:
            conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Control thread (48 Hz timing shell around ServoController)
# ---------------------------------------------------------------------------
class ControlThread(threading.Thread):
    """
    Fixed-rate loop. NOT `time.sleep(0.0208)` after each iteration: that
    makes the period 20.8 ms + compute time + OS oversleep, so the loop
    runs slower than 48 Hz and drifts. Instead we schedule against absolute
    deadlines:
        next_t += period;  sleep(next_t - now)
    so any lateness in one cycle is absorbed by sleeping less in the next.
    If we fall more than a full period behind (e.g. the OS stalled us), we
    resynchronize instead of firing a burst of catch-up iterations.
    """

    def __init__(self, controller: ServoController, shared: SharedDetection,
                 sink: CommandSink, stop_event: threading.Event):
        super().__init__(name="ControlThread", daemon=True)
        self.controller = controller
        self.shared = shared
        self.sink = sink
        self.stop_event = stop_event
        self.period = 1.0 / controller.cfg.ctrl_hz
        self.iterations = 0
        self.overruns = 0
        self.max_lateness = 0.0
        self.lateness: list[float] = []   # per-iteration lateness [s], for diagnostics
        self.t_started = 0.0
        self.last_output: ServoOutput | None = None

    @property
    def achieved_hz(self) -> float:
        elapsed = time.monotonic() - self.t_started
        return self.iterations / elapsed if elapsed > 0 else 0.0

    def run(self) -> None:
        self.t_started = next_t = time.monotonic()
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                self.max_lateness = max(self.max_lateness, now - next_t)
                if len(self.lateness) < 100_000:
                    self.lateness.append(now - next_t)

                out = self.controller.step(now, self.shared.get())
                self.last_output = out
                try:
                    self.sink.send(out)
                except Exception:  # noqa: BLE001 -- sinks shouldn't raise, but never die here
                    log.exception("command sink raised; continuing")
                self.iterations += 1

                next_t += self.period
                sleep_for = next_t - time.monotonic()
                if sleep_for > 0:
                    time.sleep(sleep_for)
                else:
                    self.overruns += 1
                    if -sleep_for > self.period:
                        next_t = time.monotonic()  # resync, don't burst
        finally:
            # Leaving the loop (Ctrl+C, error): last command is "stop turning,
            # hold position", so the drone isn't left spinning.
            stop = ServoOutput(ServoState.FAILSAFE, 0.0, True, None, math.inf)
            try:
                self.sink.send(stop)
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    from vision_tracker import ObjectDetector, VisionThread, parse_source

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="webcam index, video file, or stream URL")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--classes", nargs="+", default=["bird", "kite"])
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--hfov", type=float, default=80.0)
    ap.add_argument("--kp", type=float, default=1.5, help="yaw-rate gain [1/s]")
    ap.add_argument("--mavlink", default=None, help="e.g. udpin:0.0.0.0:14550 or /dev/ttyAMA0 (omit for dry run)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = until Ctrl+C)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    cfg = ServoConfig(hfov_deg=args.hfov, kp=args.kp)
    shared = SharedDetection()
    stop = threading.Event()
    sink: CommandSink = MavlinkSink(args.mavlink, args.baud) if args.mavlink else ConsoleSink()

    detector = ObjectDetector(args.model, args.classes, args.conf, args.imgsz)
    vision = VisionThread(parse_source(args.source), detector, shared, stop, hfov_deg=args.hfov)
    control = ControlThread(ServoController(cfg, time.monotonic()), shared, sink, stop)

    vision.start()
    control.start()
    t_end = time.monotonic() + args.duration if args.duration > 0 else math.inf
    try:
        while not stop.is_set() and time.monotonic() < t_end and control.is_alive():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        control.join(timeout=1.0)
        vision.join(timeout=2.0)
        sink.close()
        late_ms = sorted(1000 * x for x in control.lateness) or [0.0]
        log.info("control loop: %.2f Hz achieved, %d overruns, lateness p50 %.1f / p99 %.1f / max %.1f ms; "
                 "vision %.1f FPS", control.achieved_hz, control.overruns,
                 late_ms[len(late_ms) // 2], late_ms[int(0.99 * (len(late_ms) - 1))], late_ms[-1], vision.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
