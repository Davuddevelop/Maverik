# MAVERIK — Project Context for Claude (UI handoff)

Paste this whole file into Claude as context. The job: **build the frontend
UI** for an existing, working visual-servo drone tracking system. The backend,
vision, control, and telemetry are already implemented and tested — do not
rewrite them. Build the UI against the API contract in §5 and the design
language in §6.

---

## 1. What this project is
A 5-inch quadcopter with a Raspberry Pi 5 + Hailo-8L companion computer that
**visually follows a moving target** (visual servoing). A camera detects the
target, an alpha-beta filter smooths/predicts its position, and a 48 Hz control
loop steers the drone to keep the target centered. A human safety pilot keeps
manual override and kill via a FlySky radio.

**Scope boundary:** target following/tracking only. No payload/weapon effector
logic. The radio is always the authoritative hardware override.

## 2. Hardware
- Frame: TBS Source One V5 / Mark4 5"; FC+ESC: SpeedyBee F405 V4 55A (Betaflight)
- Motors: 4× Emax ECO II 2306 1700KV; props Gemfan 51466 V2; battery CNHL 6S 1300mAh
- Companion: Raspberry Pi 5 8GB + AI HAT+ (Hailo-8L, 13 TOPS); Camera Module 3
- Radio: FlySky FS-i6X + FS-iA6B (i-BUS); power 5V 5A UBEC; analog FPV for the pilot

## 3. Software architecture (already built — Python)
| File | Role |
|---|---|
| `vision_tracker.py` | YOLO/Hailo/dummy detection, pinhole pixel→angular math, `VisionThread` publishing immutable `VisionMeasurement` to a latest-value slot |
| `visual_servo.py` | alpha-beta filters (X/Y), `ServoController` state machine + P-controller, 48 Hz `ControlThread`, flight links (`ConsoleSink`/`MspSink`/`MavlinkSink`) |
| `telemetry.py` | `Telemetry` dataclass, `TelemetrySlot` (latest-value bus), `Override` kill switch |
| `dashboard.py` | **stdlib HTTP server** — serves the UI and the API in §5. This is the backend the UI talks to. |
| `dashboard/index.html` | the current UI (being replaced by Claude's build) |
| `env.py`,`train.py`,`pid_controller.py`,`evaluate.py` | PyBullet sim + PPO (V0, unrelated to the UI) |
| `test_*.py` | pytest suites (39 passing) |

State machine: `TRACKING` (target age ≤0.2s) → `COASTING` (≤0.5s) →
`SEARCHING` (≤5s, slow yaw scan) → `FAILSAFE` (>5s, neutral, manual takeover).
Operator override forces `FAILSAFE` neutral until released.

## 4. How to run (for local UI development)
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# Hardware-free bench: synthetic moving target + dashboard at :8080
.venv/bin/python visual_servo.py --dummy --enable-forward --dashboard --dashboard-port 8080
```
Then open http://localhost:8080. `--dummy` needs no camera/YOLO. The server
binds `0.0.0.0` (no auth — trusted/local network only). `dashboard.py` serves
`dashboard/index.html` at `/`, so **replacing that file replaces the UI**; the
API endpoints stay.

## 5. Backend API contract (build the UI against this)
Base URL: same origin as the page (e.g. `http://localhost:8080`).

### `GET /events` — Server-Sent Events (primary telemetry stream)
- `Content-Type: text/event-stream`. Pushes one message every ~100 ms.
- Each message: `data: <JSON>\n\n` where JSON is a **Telemetry** object (below).
- Consume with `new EventSource('/events')`; `onmessage` → `JSON.parse(e.data)`.
- Before the first control tick the payload is `{"state":"BOOT"}`.

### `GET /api/state` — one-shot telemetry (polling fallback)
- Returns the same Telemetry JSON once (or `{"state":"BOOT"}`).

### `GET /video.mjpg` — live camera feed
- `Content-Type: multipart/x-mixed-replace; boundary=frame`. Use as
  `<img src="/video.mjpg">`. The server already draws a crosshair + target box
  + error vector on the frames. Returns **503** if OpenCV isn't installed — the
  UI should show a "NO SIGNAL" placeholder on image error.

### `POST /api/override` — operator kill switch
- Request body: `{"engaged": true}` to engage, `{"engaged": false}` to release.
- Response: `{"engaged": <bool>}`. Engaging forces FAILSAFE neutral.

### Telemetry JSON schema
```jsonc
{
  "t": 3.004,                 // monotonic timestamp [s]
  "state": "TRACKING",        // TRACKING | COASTING | SEARCHING | FAILSAFE | BOOT
  "yaw_rate_deg_s": 41.4,     // commanded yaw rate, + = right/clockwise
  "fwd_m_s": 0.0,             // commanded body-forward velocity [m/s], + = forward
  "error_x": 0.623,           // filtered horizontal target offset [-1,1] or null
  "error_y": -0.031,          // filtered vertical target offset [-1,1] or null
  "age": 0.022,               // seconds since last detection; null when unknown/inf
  "vision_fps": 28.0,         // measured vision rate
  "ctrl_hz": 47.97,           // measured control-loop rate
  "link_ok": true,            // flight-controller link healthy
  "override": false           // operator override engaged
}
```
**Important:** non-finite values are serialized as `null` (never `Infinity`/
`NaN`) so `JSON.parse` always succeeds. Handle `null` in every numeric field.

### Useful constants for gauges/labels (from `ServoConfig`)
- Yaw gauge range: ±60 °/s (`max_yaw_rate_deg_s`). Forward gauge: ±0.5 m/s.
- State thresholds: tracking 0.2 s, coasting 0.5 s, failsafe 5.0 s; search yaw 20 °/s.

## 6. Design language (required)
Anduril / Lattice-style dark tactical aesthetic — the dashboard and the future
brand site must read as one product:
- Near-black background (`#0a0b0d`), panels `#101216`/`#15181e`, hairline
  borders `#23272f`, stark white text `#e7e9ec`, muted `#8a919c`.
- Monospace for all data readouts and uppercase micro-labels with wide letter-
  spacing; clean sans for body. Thin rules, generous negative space, minimal
  corner radius (≈2px), flat (no heavy gradients).
- **State-colored accents (keep these semantics):**
  TRACKING green `#34d399` · COASTING amber `#fbbf24` · SEARCHING blue `#60a5fa`
  · FAILSAFE red `#f87171`.
- Reference the current `dashboard/index.html` for the existing token set, but
  feel free to redesign the layout/visuals — just keep the API contract and the
  state-color semantics.

## 7. What the UI should show
Live video feed with target overlay; the four-state machine with the active
state highlighted; command output (yaw rate + forward, bipolar gauges); target
error X/Y and age; system health (vision FPS, control Hz, FC link, override);
a prominent **Engage/Release Override** kill button; connection status; and a
clear FAILSAFE/override banner. A product/brand site is a later phase (same
design language).

## 8. Current state / verification
- 39/39 pytest tests pass (`test_visual_servo.py`, `test_vision_tracker.py`,
  `test_merged.py`). Bench: control ~48 Hz, vision ~28 FPS; all endpoints 200;
  override forces FAILSAFE; telemetry is strict-valid JSON.
- Live UART (Betaflight MSP / ArduPilot MAVLink) and Hailo inference paths are
  implemented but **not yet tested on hardware**.
- Open decision: Betaflight+MSP vs ArduPilot/PX4 firmware (Betaflight has no
  autonomous position hold). Does not affect the UI.

## 9. Guardrails
- Tracking only; no weapon/effector logic. Keep the human radio override central.
- Don't break the backend API contract; the UI is a client of `dashboard.py`.
- Dashboard has no auth — local/trusted network only; never expose publicly.
