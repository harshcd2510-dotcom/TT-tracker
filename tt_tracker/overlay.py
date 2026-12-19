"""Resolution-aware broadcast overlay for the live feed and recording."""

import cv2
import numpy as np

from . import config

FONT = cv2.FONT_HERSHEY_SIMPLEX
MINT = (172, 244, 112)
CORAL = (102, 139, 255)
PAPER = (242, 247, 244)
MUTED = (184, 183, 164)
INK = (33, 27, 19)


class Overlay:
    def __init__(self, calib):
        self.calib = calib
        self.message = ""
        self.expiry = 0
        self.contact = None

    def event(self, event, t):
        kind, side, *details = event
        if kind == "rally_end":
            self.message = f"RALLY END   /   {side['hits']} shots"
        elif kind == "hit":
            self.message = f"{'LEFT' if side == 0 else 'RIGHT'}   /   SHOT"
        elif kind == "bounce":
            self.contact = self.calib.table_to_image(*details[1]), t
            self.message = f"{details[0].upper()}   /   BOUNCE"
        else:
            return
        self.expiry = t + (2 if kind == "rally_end" else .75)

    def draw(self, img, tracker, engine, fps, motion, pos, t):
        h, w = img.shape[:2]
        scale = min(w / 1280, h / 720)
        def point(x, y):
            return round(x * scale), round(y * scale)

        def label(text, x, y, size=.48, color=PAPER, bold=False):
            cv2.putText(img, text, point(x, y), FONT, size * scale, color,
                        max(1, round(scale * (2 if bold else 1))), cv2.LINE_AA)

        def panel(x, y, width, height):
            a, b = point(x, y)
            c, d = point(x + width, y + height)
            area = img[b:d, a:c]
            if area.size:
                cv2.addWeighted(area, .15, np.full_like(area, INK), .85, 0, area)

        width, height = w / scale, h / scale
        c = self.calib
        cv2.polylines(img, [c.image_poly], True, MINT, 1, cv2.LINE_AA)
        cv2.line(img, c.table_to_image(config.NET_X, 0),
                 c.table_to_image(config.NET_X, config.TABLE_WIDTH), PAPER, 1, cv2.LINE_AA)
        if self.contact:
            center, when = self.contact
            if t - when < .35:
                cv2.circle(img, center, round((10 + 58 * (t - when)) * scale),
                           PAPER, 2, cv2.LINE_AA)
        trail = list(tracker.trail)[-config.TRAIL_LEN:]
        for i, (a, b) in enumerate(zip(trail, trail[1:])):
            if a[3] and b[3]:
                f = (i + 1) / len(trail)
                color = tuple(int(v * (.35 + .65 * f)) for v in MINT)
                cv2.line(img, tuple(map(round, a[:2])), tuple(map(round, b[:2])),
                         color, max(1, round(4 * f * scale)), cv2.LINE_AA)
        center = pos or tracker.position()
        if center:
            cv2.circle(img, tuple(map(round, center)), round(tracker.radius + 6 * scale),
                       PAPER if pos else CORAL, 2 if pos else 1, cv2.LINE_AA)

        panel(0, 0, width, 78)
        label("TT  /  TRACKER", 22, 33, .7, MINT, True)
        status = "LOCK" if pos else "SEARCH" if tracker.lost else "COAST"
        label(f"{status}    {fps:.0f} FPS", 22, 59, .47, MUTED)
        s = engine.stats()
        metrics = [
            ("RALLY", str(engine.rally_hits), MINT),
            ("LEFT", str(engine.shots[0]), MINT),
            ("RIGHT", str(engine.shots[1]), CORAL),
            ("KM/H", f"{engine.last_speed * 3.6:.1f}" if pos else "--", PAPER),
            ("PEAK", f"{engine.top_speed * 3.6:.1f}", PAPER),
            ("RALLIES", str(s["rallies"]), PAPER),
            ("BEST", str(s["longest_rally"]), PAPER),
        ]
        for i, (name, value, color) in enumerate(metrics):
            x = 240 + (width - 240) * i / len(metrics)
            label(name, x, 25, .46, MUTED)
            label(value, x, 61, .91, color, True)

        panel(0, height - 51, width, 51)
        for i, (name, energy, color) in enumerate(zip(("L", "R"), motion, (MINT, CORAL))):
            x = 22 if i == 0 else width - 285
            label(f"{name} MOTION", x, height - 20, .45, color)
            for fraction, col in ((1, (72, 70, 61)), (energy, color)):
                cv2.line(img, point(x + 91, height - 25),
                         point(x + 91 + 158 * fraction, height - 25),
                         col, max(1, round(5 * scale)))
        label(self.message if t < self.expiry else f"{len(engine.bounces)} LANDINGS   /   AVG {s['avg_rally']:.1f}",
              width / 2 - 113, height - 18, .6, PAPER, True)

        x, y = width - 198, 126
        panel(x - 12, y - 33, 194, 140)
        label("LANDINGS", x, y - 10, .43, MUTED)
        cv2.rectangle(img, point(x, y), point(x + 170, y + 95), MUTED, 1)
        cv2.line(img, point(x + 85, y), point(x + 85, y + 95), PAPER, 1)
        for tx, ty, side in engine.bounces[-60:]:
            p = point(x + 170 * tx / config.TABLE_LENGTH, y + 95 * ty / config.TABLE_WIDTH)
            cv2.circle(img, p, max(2, round(3 * scale)), (MINT, CORAL)[side], -1, cv2.LINE_AA)
        return img
