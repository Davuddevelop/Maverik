# MAVERIK — Visual-Servo Drone Tracking

A 5-inch quadcopter with a Raspberry Pi 5 + Hailo-8L companion computer that
visually follows a moving target. Computer vision detects the target, an
alpha-beta filter smooths/predicts its position, and a 48 Hz control loop
steers the drone to keep it centered. A human safety pilot keeps manual
override and kill via the FlySky radio.

Scope: target **following / tracking**. See `PROJECT.md` for the full plan,
hardware stack, pricing, and protocol decisions.

## Layout
| Path | Role |
|---|---|
| `vision_tracker.py` | YOLO/Hailo/dummy detection, pinhole offset math, vision thread |
| `visual_servo.py` | alpha-beta filter, state machine, P-controller, 48 Hz loop, flight links |
| `telemetry.py` | telemetry bus + operator override |
| `dashboard.py` | stdlib HTTP server (SSE telemetry + MJPEG video) |
| `dashboard/index.html` | Anduril/Lattice-style ground-control UI |
| `env.py`, `train.py`, `pid_controller.py`, `evaluate.py` | PyBullet sim + PPO (V0) |
| `test_*.py` | pytest suites (no camera needed) |

## Quickstart
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Hardware-free bench: synthetic target + live dashboard at :8080
.venv/bin/python visual_servo.py --dummy --enable-forward --dashboard

# Tests
.venv/bin/python -m pytest test_visual_servo.py test_vision_tracker.py test_merged.py -q
```
Open http://localhost:8080 — live feed, state machine, command gauges, link
health, and an **Engage Override** kill switch.

## Flight links (read before wiring)
- **Betaflight** does NOT accept MAVLink position/velocity targets. Use
  `--msp /dev/ttyAMA0` (MSP_SET_RAW_RC; configure MSP RX / MSP Override ≥ 4.3).
- **ArduPilot (GUIDED) / PX4 (OFFBOARD)**: `--mavlink udpin:0.0.0.0:14550` or a
  UART. Betaflight has no autonomous position hold — true hover needs
  ArduPilot/PX4 + GPS.
- Dry-run (console) is the default; live output is opt-in via `--msp`/`--mavlink`.
- The radio remains the authoritative hardware override in all cases.

## Safety
The dashboard has no authentication — run it on a trusted/local network only.
Bench-test with props removed before any live UART work.
