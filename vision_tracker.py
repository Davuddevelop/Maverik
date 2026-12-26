"""
Vision tracker: detect an object with YOLO and report its offset from the
image center (the error signal a future steering controller will consume).

Pipeline per frame:
    camera / video frame (BGR, H x W)
        -> YOLOv8n detection, filtered to the requested COCO classes
        -> pick ONE target (highest confidence)
        -> bounding-box center (cx, cy)              [pixels]
        -> offset from image center (dx, dy)         [pixels]
        -> normalized offset (nx, ny) in [-1, 1]     [unitless]
        -> angular offset (yaw_err, pitch_err)       [degrees]  (pinhole model)
        -> printed to the terminal

Usage:
    python vision_tracker.py                          # webcam 0, classes bird+kite
    python vision_tracker.py --source flight.mp4 --show
    python vision_tracker.py --classes person --hfov 78 --show
    python vision_tracker.py --source rtsp://<camera-ip>/stream

As a library, VisionThread + SharedDetection run the detector in the
background and publish the latest measurement for visual_servo.py.

Image coordinate convention (OpenCV): origin at the TOP-LEFT pixel,
+x to the right, +y DOWN. So:
    dx > 0  -> target is right of center  -> yaw right to center it
    dy > 0  -> target is BELOW center     -> pitch the camera down
The sign flip on y (down is positive) is the most common bug when wiring
this into a controller -- be deliberate about it there.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Pure math (no OpenCV / YOLO needed -> unit-testable)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TargetOffset:
    """Where the target is relative to the optical center."""

    cx: float          # bbox center x [px]
    cy: float          # bbox center y [px]
    dx: float          # cx - W/2 [px]   (+ = right)
    dy: float          # cy - H/2 [px]   (+ = down)
    nx: float          # dx / (W/2)  in [-1, 1]
    ny: float          # dy / (H/2)  in [-1, 1]
    yaw_deg: float     # horizontal angle to target [deg] (+ = right)
    pitch_deg: float   # vertical angle to target   [deg] (+ = down)


def focal_length_px(width_px: int, hfov_deg: float) -> float:
    """
    Pinhole camera model. A ray at angle theta from the optical axis hits
    the image plane at  x = f * tan(theta)  (x in pixels from the center).
    The image edge (x = W/2) corresponds to theta = HFOV/2, so:
        f = (W/2) / tan(HFOV/2)
    """
    return (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def compute_offset(box_xyxy: np.ndarray, frame_w: int, frame_h: int, hfov_deg: float) -> TargetOffset:
    """
    Args:
        box_xyxy: [x1, y1, x2, y2] bounding box in pixels.
        frame_w, frame_h: image size in pixels.
        hfov_deg: the camera's horizontal field of view in degrees.
    """
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    # Offset from the image center. (Strictly, it should be measured from the
    # *principal point* (cx0, cy0) obtained by camera calibration, which is
    # usually a few pixels off-center. W/2, H/2 is fine until you calibrate.)
    dx, dy = cx - frame_w / 2.0, cy - frame_h / 2.0

    # Normalized offset: resolution-independent, handy as a controller input.
    nx, ny = dx / (frame_w / 2.0), dy / (frame_h / 2.0)

    # Angular offset: invert x = f * tan(theta)  ->  theta = atan(x / f).
    # Assuming square pixels, the same focal length (in px) applies to y.
    # Unlike nx, ny this is in physical units, so it stays meaningful if you
    # change camera or resolution, and it's what a gimbal / yaw controller
    # actually wants. Note the relation is NOT linear near the edges of a
    # wide-angle lens (and real lenses add distortion on top -- undistort
    # with cv2.undistortPoints once you have calibration data).
    f = focal_length_px(frame_w, hfov_deg)
    yaw = math.degrees(math.atan2(dx, f))
    pitch = math.degrees(math.atan2(dy, f))
    return TargetOffset(cx, cy, dx, dy, nx, ny, yaw, pitch)


# ---------------------------------------------------------------------------
# Detector wrapper
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    box_xyxy: np.ndarray   # [x1, y1, x2, y2] pixels


class ObjectDetector:
    """Thin wrapper around an Ultralytics YOLO model, restricted to some classes."""

    def __init__(self, model_path: str, class_names: list[str], conf: float, imgsz: int):
        # Imported here so the pure math above can be used/tested without
        # pulling in torch + ultralytics.
        from ultralytics import YOLO

        # First run downloads the weights (yolov8n.pt is ~6 MB, 3.2M params:
        # the smallest/fastest YOLOv8 variant, the right default for an
        # onboard computer).
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz

        # COCO class names -> integer ids, so YOLO filters inside the model
        # (cheaper than filtering afterwards). model.names is {id: name}.
        name_to_id = {name: i for i, name in self.model.names.items()}
        unknown = [c for c in class_names if c not in name_to_id]
        if unknown:
            raise ValueError(f"Unknown class(es) {unknown}. Valid: {sorted(name_to_id)}")
        self.class_ids = [name_to_id[c] for c in class_names]

        # Warm-up: the FIRST inference is slow (layer fusing, memory
        # allocation, kernel selection) and mostly Python, so it holds the
        # GIL for seconds. Do it now, before any real-time thread starts --
        # measured: without this, the 48 Hz control loop stalled for 400+ ms.
        self.model.predict(np.zeros((imgsz, imgsz, 3), dtype=np.uint8), imgsz=imgsz, verbose=False)

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            frame_bgr, classes=self.class_ids, conf=self.conf, imgsz=self.imgsz, verbose=False
        )[0]
        boxes = result.boxes
        return [
            Detection(
                class_name=self.model.names[int(c)],
                confidence=float(s),
                box_xyxy=b,
            )
            for b, s, c in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())
        ]


def select_target(detections: list[Detection]) -> Detection | None:
    """
    Pick the single object to steer toward. Highest confidence is the
    simplest policy. Note it can make the target "jump" between two objects
    from frame to frame; for steering you'll eventually want an ID-based
    tracker (e.g. model.track(..., persist=True) with ByteTrack) so you
    stay locked on the same object.
    """
    return max(detections, key=lambda d: d.confidence, default=None)


# ---------------------------------------------------------------------------
# Alternative detector / frame backends (Pi hardware + hardware-free bench)
# ---------------------------------------------------------------------------
class DummyDetector:
    """Synthetic moving target with periodic dropouts, for bench tests.

    Implements the same detect(frame) -> list[Detection] interface as
    ObjectDetector, so it drops into VisionThread with no camera and no torch.
    """

    def __init__(self, w: int = 640, h: int = 480,
                 dropout_period: float = 4.0, dropout_len: float = 1.0):
        self.w, self.h = w, h
        self.dropout_period, self.dropout_len = dropout_period, dropout_len
        self._t0 = time.monotonic()

    def detect(self, frame_bgr) -> list[Detection]:
        t = time.monotonic() - self._t0
        if (t % self.dropout_period) >= (self.dropout_period - self.dropout_len):
            return []  # simulate occlusion / motion blur
        cx = self.w / 2 + 0.35 * self.w * math.sin(0.7 * t)
        cy = self.h / 2 + 0.20 * self.h * math.sin(1.1 * t)
        box = np.array([cx - 40, cy - 40, cx + 40, cy + 40], dtype=float)
        return [Detection(class_name="dummy", confidence=0.99, box_xyxy=box)]


class HailoDetector:
    """Hailo-8L inference backend (Raspberry Pi AI HAT+).

    Same detect(frame) -> list[Detection] interface as ObjectDetector. Wire up
    on the Pi with the hailo-all apt package (hailo_platform / HailoRT) and a
    compiled YOLO .hef, or the picamera2 + TAPPAS / DeGirum examples. detect()
    must return boxes in pixels of the frame passed in.
    """

    def __init__(self, hef_path: str, class_names: list[str], conf: float = 0.35):
        self.hef_path, self.class_names, self.conf = hef_path, class_names, conf
        raise NotImplementedError(
            "Plug in the HailoRT inference pipeline here (see docstring)."
        )

    def detect(self, frame_bgr) -> list[Detection]:
        raise NotImplementedError


def dummy_source(w: int = 640, h: int = 480, fps: float = 30.0, stop_event=None):
    """Yield blank frames at ~fps for hardware-free bench runs."""
    period = 1.0 / fps
    while stop_event is None or not stop_event.is_set():
        start = time.monotonic()
        yield np.zeros((h, w, 3), dtype=np.uint8)
        time.sleep(max(0.0, period - (time.monotonic() - start)))


def picamera2_source(w: int = 640, h: int = 480, stop_event=None):
    """Yield frames from the Pi CSI camera via picamera2 (system apt package)."""
    from picamera2 import Picamera2

    picam = Picamera2()
    picam.configure(picam.create_video_configuration(
        main={"size": (w, h), "format": "RGB888"}))
    picam.start()
    try:
        while stop_event is None or not stop_event.is_set():
            yield picam.capture_array()
    finally:
        picam.stop()


# ---------------------------------------------------------------------------
# Threaded vision (producer side of visual_servo.py)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VisionMeasurement:
    """
    One detection, as published to the control thread.

    Frozen (immutable) on purpose: the control thread receives a reference
    to the same object the vision thread created. If it were mutable, the
    vision thread could change it while the controller is halfway through
    reading it.
    """

    timestamp: float    # time.monotonic() at frame CAPTURE (not after inference)
    error_x: float      # (cx - W/2) / (W/2), in [-1, 1]; + = target right of center
    confidence: float
    class_name: str
    error_y: float = 0.0  # (cy - H/2) / (H/2), in [-1, 1]; + = target below center


class SharedDetection:
    """
    Thread-safe "latest value" slot: the vision thread overwrites it, the
    control thread reads it. No queue on purpose -- the controller only ever
    wants the NEWEST measurement; a backlog of old ones would be useless.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: VisionMeasurement | None = None

    def update(self, m: VisionMeasurement) -> None:
        with self._lock:
            self._latest = m

    def get(self) -> VisionMeasurement | None:
        with self._lock:
            return self._latest


class VisionThread(threading.Thread):
    """
    Reads frames, runs YOLO, publishes VisionMeasurement on every detection.

    Runs as fast as the model allows (~13 FPS on a CPU). It does NOT publish
    "no detection" messages: the control thread infers target loss from how
    OLD the latest measurement is. Nice side effect: if this thread dies or
    the camera unplugs, measurements simply go stale and the controller
    falls through SEARCHING -> FAILSAFE without any special handling.
    """

    def __init__(self, source, detector, shared: SharedDetection,
                 stop_event: threading.Event, hfov_deg: float = 80.0,
                 frame_provider=None):
        super().__init__(name="VisionThread", daemon=True)
        self.source = source
        self.detector = detector
        self.shared = shared
        self.stop_event = stop_event
        self.hfov_deg = hfov_deg
        # Optional iterable of frames (e.g. picamera2 or a synthetic bench
        # source). When given, it replaces the OpenCV VideoCapture path so the
        # same thread works on the Pi CSI camera or without any camera at all.
        self.frame_provider = frame_provider
        self.fps = 0.0
        self.log = logging.getLogger("vision")
        # Latest frame + annotation, published for the dashboard video feed.
        self.last_frame = None
        self.last_target: Detection | None = None
        self.last_off: TargetOffset | None = None

    def _process(self, frame, t_capture: float) -> None:
        target = select_target(self.detector.detect(frame))
        off = None
        if target is not None:
            h, w = frame.shape[:2]
            off = compute_offset(target.box_xyxy, w, h, self.hfov_deg)
            self.shared.update(VisionMeasurement(
                t_capture, off.nx, target.confidence, target.class_name, error_y=off.ny))
        self.last_frame, self.last_target, self.last_off = frame, target, off

    def _tick_fps(self, t_prev: float) -> float:
        t_now = time.monotonic()
        self.fps = 0.9 * self.fps + 0.1 / max(t_now - t_prev, 1e-6)
        return t_now

    def run(self) -> None:
        if self.frame_provider is not None:
            t_prev = time.monotonic()
            for frame in self.frame_provider:
                if self.stop_event.is_set():
                    break
                self._process(frame, time.monotonic())
                t_prev = self._tick_fps(t_prev)
            return

        import cv2

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.log.error("could not open video source %r", self.source)
            return
        # Webcams buffer several frames by default. With a 13 FPS consumer
        # that means we'd process frames that are hundreds of ms old. A
        # buffer of 1 keeps latency low (not every backend honors it).
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        t_prev = time.monotonic()
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                # Stamp the measurement with CAPTURE time: the target was at
                # this position when the frame was taken, not when YOLO
                # finished ~75 ms later. The filter uses this to compensate
                # for vision latency.
                t_capture = time.monotonic()
                if not ok:
                    self.log.warning("video source ended or disconnected")
                    break
                self._process(frame, t_capture)
                t_prev = self._tick_fps(t_prev)
        finally:
            cap.release()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def draw_overlay(frame, target: Detection | None, off: TargetOffset | None, fps: float) -> None:
    import cv2

    h, w = frame.shape[:2]
    center = (w // 2, h // 2)
    cv2.drawMarker(frame, center, (255, 255, 255), cv2.MARKER_CROSS, 30, 2)
    if target is not None and off is not None:
        x1, y1, x2, y2 = target.box_xyxy.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.line(frame, center, (int(off.cx), int(off.cy)), (0, 255, 255), 2)  # error vector
        cv2.putText(frame, f"{target.class_name} {target.confidence:.2f}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"{fps:5.1f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def parse_source(src: str):
    # "0", "1", ... -> webcam index (int); anything else -> file path / URL.
    return int(src) if src.isdigit() else src


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="webcam index, video file, or stream URL")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--classes", nargs="+", default=["bird", "kite"], help="COCO class names to track")
    ap.add_argument("--conf", type=float, default=0.35, help="minimum detection confidence")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO inference resolution")
    ap.add_argument("--hfov", type=float, default=70.0, help="camera horizontal field of view [deg]")
    ap.add_argument("--show", action="store_true", help="display annotated frames (needs a display)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until end)")
    args = ap.parse_args()

    import cv2

    detector = ObjectDetector(args.model, args.classes, args.conf, args.imgsz)
    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        print(f"ERROR: could not open video source {args.source!r}", file=sys.stderr)
        return 1

    frame_idx, fps, t_prev = 0, 0.0, time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:  # end of file, or camera disconnected
                break

            h, w = frame.shape[:2]
            target = select_target(detector.detect(frame))
            off = compute_offset(target.box_xyxy, w, h, args.hfov) if target else None

            # FPS as an exponential moving average: fps <- 0.9*fps + 0.1*(1/dt).
            # The raw 1/dt is very noisy frame to frame.
            t_now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-6) if frame_idx else 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now

            if off is not None:
                print(
                    f"frame={frame_idx:5d}  {target.class_name:>6s} conf={target.confidence:.2f}  "
                    f"px_offset=({off.dx:+7.1f}, {off.dy:+7.1f})  "
                    f"norm=({off.nx:+.3f}, {off.ny:+.3f})  "
                    f"angle=(yaw {off.yaw_deg:+6.2f}deg, pitch {off.pitch_deg:+6.2f}deg)  "
                    f"fps={fps:5.1f}",
                    flush=True,
                )
            else:
                print(f"frame={frame_idx:5d}  NO TARGET  fps={fps:5.1f}", flush=True)

            if args.show:
                draw_overlay(frame, target, off, fps)
                cv2.imshow("vision_tracker", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Always release the camera, or it can stay locked for other programs.
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
