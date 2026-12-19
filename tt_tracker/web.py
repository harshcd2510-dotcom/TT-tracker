"""Browser output: MJPEG stream + live stats page.

Serve the annotated feed at http://localhost:PORT/ - the video is a
multipart JPEG stream (<img src="/stream">) and /stats.json returns the
current engine stats, polled once a second by the page.
"""

import json
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

PAGE = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")


def save_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    path.write_text(PAGE.replace("/*snapshot*/null", payload), encoding="utf-8")


class _State:
    def __init__(self):
        self.jpeg = None
        self.stats = {}
        self.cond = threading.Condition()

    def push_frame(self, img, stats):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        with self.cond:
            self.jpeg = buf.tobytes()
            self.stats = stats
            self.cond.notify_all()


def make_server(state: _State, port: int) -> ThreadingHTTPServer:

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="text/html"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE)
            elif self.path == "/stats.json":
                self._send(200, json.dumps(state.stats), "application/json")
            elif self.path == "/stream":
                self._mjpeg()
            else:
                self._send(404, "not found", "text/plain")

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while True:
                    with state.cond:
                        state.cond.wait(timeout=2.0)
                        jpg = state.jpeg
                    if jpg is None:
                        continue
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode()
                        + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
