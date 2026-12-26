"""Ground-control dashboard server.

Stdlib only (http.server + threading). Telemetry is pushed over Server-Sent
Events; the camera feed is MJPEG. cv2 is optional — without it the video
endpoint returns 503 and the UI shows NO SIGNAL, but telemetry still works.

Security note: no authentication. Run on a trusted/local network only (the
Pi's ground-station link), never exposed to the public internet.
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "dashboard", "index.html")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence per-request stderr spam
        pass

    def _send(self, code, ctype, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(INDEX, "rb") as f:
                self._send(200, "text/html; charset=utf-8", f.read())
        elif self.path == "/api/state":
            t = self.server.telemetry.get()
            self._send(200, "application/json",
                       json.dumps(t.to_json() if t else {"state": "BOOT"}).encode())
        elif self.path == "/events":
            self._sse()
        elif self.path == "/video.mjpg":
            self._video()
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        if self.path == "/api/override":
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            engaged = bool(data.get("engaged"))
            if engaged:
                self.server.override.engage()
            else:
                self.server.override.release()
            self._send(200, "application/json", json.dumps({"engaged": engaged}).encode())
        else:
            self._send(404, "text/plain", b"not found")

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            while not self.server.shutdown_flag.is_set():
                t = self.server.telemetry.get()
                payload = t.to_json() if t else {"state": "BOOT"}
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.1)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _video(self):
        try:
            import cv2
        except ImportError:
            self._send(503, "text/plain", b"video unavailable (cv2 not installed)")
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while not self.server.shutdown_flag.is_set():
                vision = self.server.vision
                frame = vision.last_frame
                if frame is not None:
                    img = frame.copy()
                    h, w = img.shape[:2]
                    center = (w // 2, h // 2)
                    cv2.drawMarker(img, center, (255, 255, 255), cv2.MARKER_CROSS, 28, 1)
                    tgt, off = vision.last_target, vision.last_off
                    if tgt is not None and off is not None:
                        x1, y1, x2, y2 = tgt.box_xyxy.astype(int)
                        cv2.rectangle(img, (x1, y1), (x2, y2), (80, 220, 120), 2)
                        cv2.line(img, center, (int(off.cx), int(off.cy)), (80, 220, 220), 1)
                    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                                         + buf.tobytes() + b"\r\n")
                        self.wfile.flush()
                time.sleep(1 / 20)
        except (BrokenPipeError, ConnectionResetError):
            pass


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, telemetry, vision, override, port: int):
        self.telemetry = telemetry
        self.vision = vision
        self.override = override
        self.shutdown_flag = threading.Event()
        super().__init__(("0.0.0.0", port), _Handler)

    def shutdown(self):
        self.shutdown_flag.set()
        super().shutdown()


def start_dashboard(telemetry, vision, override, port: int = 8080) -> DashboardServer:
    server = DashboardServer(telemetry, vision, override, port)
    threading.Thread(target=server.serve_forever, name="dashboard", daemon=True).start()
    return server
