# MASTER PROJECT FILE — Autonomous Visual-Servo Drone Tracking System

Consolidated: 2026-12-27. Phase: hardware procured → software architecture.
Scope of this file and of the code in `drone_tracker/`: **target following /
visual servoing**. Payload-effector design and prompt-rewording strategies to
evade other tools' safety reviews are intentionally excluded.

---

## 1. Concept
5-inch quadcopter + Raspberry Pi 5 companion computer. Computer vision detects
a moving target, an alpha-beta filter smooths/predicts its position, and a
48 Hz control loop steers the drone to keep the target centered. A human
safety pilot retains manual override and kill via the FlySky radio.

## 2. Phased plan
- **V0 — Digital twin (pure software):** PyBullet/Gymnasium simulation,
  PPO experiments on a laptop GPU, YOLO training on recorded footage.
  The `maverik` repo contains V0 sim code (`env.py`, `train.py`,
  `pid_controller.py`) plus the vision/servo stack (`vision_tracker.py`,
  `visual_servo.py`). As of 2026-12-27 the separate `drone_tracker/` prototype
  was merged into these modules (Betaflight MSP link, forward channel, Hailo /
  dummy backends, telemetry + dashboard) and retired. Bench mode runs the full
  pipeline without hardware: `python visual_servo.py --dummy --dashboard`.
- **V1 — Manual airframe:** build and fly manually; Pi runs vision on the desk
  only (camera + Hailo inference proven, no FC wiring).
- **V2 — Integrated tracking:** Pi wired to FC UART; autonomous target
  following with radio override. Requires the protocol decisions in §5.

## 3. Hardware stack (procured)
| Subsystem | Component | Notes |
|---|---|---|
| Frame | TBS Source One V5 / Mark4 5" | carbon fiber |
| FC + ESC | SpeedyBee F405 V4, 55A 4-in-1 | Betaflight, 8 kHz PID, 3–6S |
| Motors | 4× Emax ECO II 2306 1700KV | 1700KV suits 6S |
| Props | Gemfan Hurricane 51466 V2 5.1" tri-blade | buy spares |
| Battery | CNHL 6S 1300mAh 130C, XT60 | 22.2V |
| Companion | Raspberry Pi 5 8GB + active cooler | |
| AI accel | AI HAT+ (Hailo-8L, 13 TOPS) | PCIe, YOLO ~30 FPS |
| Vision cam | Raspberry Pi Camera Module 3 | rolling shutter + AF — see §7 |
| Radio | FlySky FS-i6X + FS-iA6B (i-BUS) | manual override / kill |
| Power | 5V 5A UBEC from 6S | margin concern — see §7 |
| FPV (pilot) | Caddx Ant + Rush Tank VTX | analog, safety pilot only |
| Servo | SG90 | generic actuator bench tests only |

## 4. Software architecture (unified codebase)
The earlier `drone_tracker/` prototype was merged into the repo's existing
modules and retired. One implementation now spans sim → vision → servo → UI:

- **Vision (`vision_tracker.py`):** pinhole pixel→angular math, YOLO detector
  (Ultralytics CPU) with warm-up, plus `HailoDetector` (Hailo-8L stub) and
  `DummyDetector` (hardware-free bench). `VisionThread` publishes immutable
  `VisionMeasurement` (error_x, error_y, capture-time stamp) to a latest-value
  slot; accepts OpenCV, picamera2, or synthetic frame sources.
- **Servo (`visual_servo.py`):** validated `ServoConfig`, timestamped alpha-beta
  filters (X and Y), pure-logic `ServoController` (bearing-based P, state machine
  TRACKING/COASTING/SEARCHING/FAILSAFE, boot handling, failsafe latch, search
  direction), optional forward channel. 48 Hz `ControlThread` with absolute-
  deadline scheduling + lateness diagnostics.
- **Links (`CommandSink`):** `ConsoleSink` (dry-run default), `MspSink`
  (Betaflight MSP_SET_RAW_RC), `MavlinkSink` (ArduPilot/PX4, robust reconnect +
  heartbeat watchdog; body-forward velocity when enabled).
- **Telemetry/UI (`telemetry.py`, `dashboard.py`, `dashboard/index.html`):**
  control thread publishes a `Telemetry` snapshot; an stdlib HTTP server pushes
  it over SSE and streams MJPEG video; Anduril/Lattice-style ground-control UI
  with state machine, command gauges, link health, and an operator override kill.
- **Sim (unchanged):** `env.py`, `train.py`, `pid_controller.py`, `evaluate.py`.

## 5. Protocol decisions (corrections to the original brief)
1. **Betaflight ≠ MAVLink control.** `SET_POSITION_TARGET_LOCAL_NED` is
   ArduPilot/PX4 only; Betaflight MAVLink is telemetry. Options:
   a) stay on Betaflight → MSP RC injection (MSP RX or MSP Override ≥4.3);
   b) flash ArduPilot/PX4 on the F405 → real GUIDED/OFFBOARD velocity control.
2. **No autonomous hover on Betaflight.** SEARCHING/FAILSAFE "hover" is only
   self-leveling; it drifts. Position hold needs ArduPilot/PX4 + GPS.
3. UART budget is fine: MSP RC ≈1.1 kB/s, MAVLink ≈3 kB/s at 48 Hz — both fit
   115200 baud. Use a spare FC UART, not USB. On the Pi enable the UART and
   disable the serial console; confirm the device name (`ttyAMA0` vs `ttyS0`).

## 6. AliExpress / current pricing (checked 2026-12-27)
"seen" = price visible in search results today; "est" = reference estimate,
verify on the listing. AliExpress prices fluctuate daily and vary by seller.

| Item | Price (USD) | Basis |
|---|---|---|
| Mark4 5" frame | $20–30 | est |
| SpeedyBee F405 V4 55A stack | $70–84 | seen ($83.60 listing; official $69.99) |
| Emax ECO II 2306 1700KV ×4 | $65 | seen (official-store 4-pc lot $65.45; single $17.41) |
| Gemfan 51466 V2, 2 pairs | $5.76 | seen (≈$12 for 4 pairs) |
| CNHL 6S 1300mAh ×2 | $62–80 | seen (2-pack $62.48–79.57) |
| FlySky FS-i6X + FS-iA6B | $46–57 | seen ($46.19, 118 sold) |
| UBEC 5V 5A | $5–10 | est |
| XT60 pigtails | $2–5 | est |
| SG90 servo | $2–4 | est |
| **Drone body subtotal** | **≈$280–330** | |
| Raspberry Pi 5 8GB | **$80 official reseller** | seen (PiShop). AliExpress listings currently inflated $137–240 — do NOT buy there |
| AI HAT+ 13 TOPS (Hailo-8L) | $70 | seen (raspberrypi.com / Seeed / Argon40) |
| Camera Module 3 | $25–35 | official MSRP; AliExpress full of clones |
| Active cooler + 64GB SD | $15–20 | est |
| **Compute subtotal** | **≈$190–205** | buy from official resellers |
| ISDT Q6 Nano charger | $40–50 | est — needs a DC PSU, see §7 |
| Caddx Ant (optional FPV) | $19–22 | est |
| Rush Tank Mini VTX (optional) | $30–45 | est |

**Totals:** core tracking build ≈ **$510–580** (body + compute + charger).
With analog FPV add ≈$50–65, plus **goggles, which are missing from the list**
(≈$60–90, e.g. Eachine EV800D). Realistic all-in: **$620–730**. The $500
target is only reachable by deferring FPV gear and charger extras.

Strategy confirmed: **drone body from AliExpress, compute (Pi/HAT/camera)
from official resellers** — AliExpress offers no advantage on compute parts
and current Pi 5 listings there are overpriced.

## 7. Gaps & risks
- **Missing items:** FPV goggles/monitor for the safety pilot; DC power supply
  for the Q6 Nano (it is not an AC charger); smoke stopper for first power-up;
  spare arms/props; threadlocker.
- **Camera Module 3:** rolling shutter + autofocus hunting will blur a fast
  target. Lock focus manually; consider the Pi Global Shutter Camera later.
- **Power margin:** Pi 5 + Hailo + camera can approach/exceed 5A at 5V under
  load. A 5V 5A UBEC is marginal — prefer 6–8A, and use the official 27W PSU
  on the bench.
- **LiPo shipping:** batteries from AliExpress face shipping restrictions;
  the CNHL official store is often comparable in price and more reliable.
- **Betaflight autonomy ceiling:** see §5 — decide firmware before V2 wiring.
- **Bench bug already fixed:** naming a thread attribute `_stop` shadows
  `threading.Thread._stop()` and breaks `join()`; renamed to `_stop_evt`.

## 8. Next steps
1. Decide firmware path: Betaflight+MSP vs ArduPilot/PX4 on the F405 (§5).
2. Implement `HailoYoloDetector.detect()` on the Pi (hailo-all apt package,
   compiled YOLO .hef, picamera2 pipeline) — V1 desk milestone.
3. Bench-test MSP framing against the FC with props removed (`--link msp
   --live`), verify channel mapping and MSP-override failsafe behavior.
4. Tune `kp_yaw`, `kp_fwd`, deadband, and filter gains in simulation (V0).
5. Order missing items (goggles, PSU, smoke stopper) before first power-up.

## 9. Verification log
- 2026-12-27: merged prototype into repo modules; retired `drone_tracker/`.
- 2026-12-27: `pytest test_visual_servo.py test_vision_tracker.py test_merged.py`
  → 39 passed (29 pre-existing + 10 new; no regressions).
- 2026-12-27: `visual_servo.py --dummy --enable-forward --dashboard` bench →
  control ~48 Hz, vision ~28 FPS; dashboard `/`, `/video.mjpg`, `/api/state`
  return 200; override forces FAILSAFE neutral; telemetry is strict-valid JSON.
  Live UART (MSP/MAVLink) and Hailo paths not yet tested (no hardware here).
