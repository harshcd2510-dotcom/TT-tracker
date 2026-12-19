"""Guided side-view setup and table-plane geometry."""

import json

import cv2
import numpy as np

from . import config

TABLE_POINTS_M = np.array([
    [0, 0], [config.TABLE_LENGTH, 0],
    [config.TABLE_LENGTH, config.TABLE_WIDTH], [0, config.TABLE_WIDTH],
], dtype=np.float32)
WIN = "TT Tracker - setup"
MINT = (183, 244, 117)
WHITE = (242, 246, 245)
INK = (33, 27, 19)


def order_corners(points):
    """Group by table end, then by far/near edge for a side view."""
    p = np.asarray(points, dtype=float)
    left, right = np.split(p[p[:, 0].argsort()], 2)
    return np.vstack((left[left[:, 1].argsort()], right[right[:, 1].argsort()]))[[0, 2, 3, 1]]


def suggest_table(frame):
    """Propose a saturated blue/green tabletop. Always require visual review."""
    h, w = frame.shape[:2]
    scale = min(1, 720 / w)
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    mask = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV),
                       (34, 100, 55), (133, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 13), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(contour)
        if cv2.contourArea(hull) < 0.025 * w * h * scale**2:
            continue
        quad = cv2.approxPolyDP(hull, 0.016 * cv2.arcLength(hull, True), True)
        if len(quad) != 4:
            continue
        try:
            cal = Calibration(order_corners(quad.reshape(4, 2) / scale))
            cal.check_frame(w, h)
            if cal.length_px > 0.35 * w:
                return cal
        except ValueError:
            continue
    return None


class Calibrator:
    def __init__(self):
        self.points = []
        self.scale = 1
        self.live = True

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= y - 70 < self.height:
            if len(self.points) == 4:
                self.points.clear()
            self.live = False
            self.points.append((x / self.scale, (y - 70) / self.scale))

    def preview(self, frame, color):
        h, w = frame.shape[:2]
        self.scale = min(1100 / w, 650 / h)
        img = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
        self.height, width = img.shape[:2]
        cal = None
        msg = f"Click all four tabletop corners in any order   /   {len(self.points)} of 4"
        if len(self.points) == 4:
            try:
                cal = Calibration(order_corners(self.points))
                cal.check_frame(w, h)
            except ValueError as exc:
                cal = None
                msg = str(exc)
        if cal:
            poly = np.rint(cal.image_points * self.scale).astype(np.int32)
            cv2.polylines(img, [poly], True, MINT, 2, cv2.LINE_AA)
            net = [tuple(np.int32(np.array(cal.table_to_image(config.NET_X, y)) * self.scale))
                   for y in (0, config.TABLE_WIDTH)]
            cv2.line(img, *net, WHITE, 2, cv2.LINE_AA)
            msg = "Check outline and net   /   Enter to play   /   Click to redraw"
            if cal.length_px < w * .45:
                msg = "Move closer for a larger ball image   /   Enter to continue"
            elif cal.depth_px < .08 * h:
                msg = "Raise the camera for clearer landings   /   Enter to continue"
            elif min(poly[:, 0]) < .05 * width or max(poly[:, 0]) > .95 * width:
                msg = "Step back to include both paddles   /   Enter to continue"
        for p in self.points:
            pt = tuple(np.int32(np.array(p) * self.scale))
            cv2.circle(img, pt, 7, INK, -1, cv2.LINE_AA)
            cv2.circle(img, pt, 5, MINT, -1, cv2.LINE_AA)

        img = cv2.copyMakeBorder(img, 70, 62, 0, 0, cv2.BORDER_CONSTANT, value=INK)
        def label(text, y, size, col):
            length = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]
            cv2.putText(img, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX,
                        size * min(1, (width - 36) / length), col, 1, cv2.LINE_AA)
        mode = "PREVIEW" if self.live else "FROZEN"
        label(f"TT  /  SETUP      {mode}      {w} x {h}      BALL   {color.upper()}", 26, .58, MINT)
        label(msg, 55, .65, WHITE)
        label("Elevated side view   /   Keep the long edges horizontal and both players in frame",
              self.height + 94, .52, WHITE)
        label("O Orange    W White    A Find table    U Undo    R Reframe    Esc Cancel",
              self.height + 118, .52, MINT)
        return img, cal

    def run(self, frame, color, saved=None, camera=None):
        suggestion = saved or suggest_table(frame)
        if suggestion:
            self.points = suggestion.image_points.tolist()
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, self._on_mouse)
        try:
            while True:
                if self.live and camera is not None:
                    ok, frame = camera.read()
                    if not ok:
                        raise SystemExit("Camera disconnected during setup")
                img, cal = self.preview(frame, color)
                cv2.imshow(WIN, img)
                key = cv2.waitKey(25) & 0xff
                if key == 27 or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    return None
                if key in (10, 13) and cal:
                    return cal, color
                if key in (ord('o'), ord('w')):
                    color = 'orange' if key == ord('o') else 'white'
                if key == ord('u') and self.points:
                    self.points.pop()
                if key in (ord('r'), ord('a')):
                    suggestion = suggest_table(frame) if key == ord('a') else None
                    self.points = suggestion.image_points.tolist() if suggestion else []
                    self.live = True
        finally:
            cv2.destroyWindow(WIN)


class Calibration:
    """Far left, far right, near right, near left in source pixels."""

    def __init__(self, image_points):
        p = self.image_points = np.asarray(image_points, dtype=np.float64)
        if (p.shape != (4, 2) or not np.isfinite(p).all() or np.max(abs(p)) > 1e6
                or not np.array_equal(order_corners(p), p)
                or not cv2.isContourConvex(p.astype(np.float32))):
            raise ValueError("Use four distinct corners in side view, far left clockwise")
        self.axis = p[[1, 2]].mean(0) - p[[0, 3]].mean(0)
        self.length_px = np.linalg.norm(self.axis)
        self.axis /= self.length_px
        self.normal = np.array([-self.axis[1], self.axis[0]])
        self.depth_px = min((p[3] - p[0]) @ self.normal, (p[2] - p[1]) @ self.normal)
        if self.depth_px < max(4, .025 * self.length_px):
            raise ValueError("Raise the camera so all four corners are separated")
        if abs(self.axis[1]) > .5 or self.depth_px > self.length_px:
            raise ValueError("Use a side view with the long edge running left to right")
        self.H_img_to_table = cv2.getPerspectiveTransform(p.astype(np.float32), TABLE_POINTS_M)
        self.H_table_to_img = np.linalg.inv(self.H_img_to_table)
        self.center = np.array(self.table_to_image(config.NET_X, config.TABLE_WIDTH / 2))
        self.image_poly = p.astype(np.int32)

    def check_frame(self, width, height):
        if (self.image_points < 0).any() or (self.image_points >= [width, height]).any():
            raise ValueError("Corners must be inside the current frame")

    def image_to_table(self, x: float, y: float) -> np.ndarray:
        pt = np.array([x, y, 1.0])
        out = self.H_img_to_table @ pt
        if abs(out[2]) < 1e-9:
            return np.array([np.inf, np.inf])
        return out[:2] / out[2]

    def table_to_image(self, x: float, y: float) -> tuple[int, int]:
        pt = np.array([x, y, 1.0])
        out = self.H_table_to_img @ pt
        p = out[:2] / out[2]
        return int(p[0]), int(p[1])

    def on_table(self, table_xy, margin: float = 0.0) -> bool:
        x, y = table_xy
        return (-margin <= x <= config.TABLE_LENGTH + margin
                and -margin <= y <= config.TABLE_WIDTH + margin)

    def net_image_x(self) -> int:
        """Image x-coordinate of the net (table x = L/2, mid width)."""
        return self.table_to_image(config.NET_X, config.TABLE_WIDTH / 2)[0]

    def save(self, path, size=None, source=None, color=None):
        with open(path, "w") as f:
            json.dump({"image_points": self.image_points.tolist(),
                       "size": size, "source": source, "color": color}, f)

    @staticmethod
    def load(path, size=None, source=None):
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or "image_points" not in data:
            raise ValueError("Missing table corners")
        if source and data.get("source") not in (None, source):
            raise ValueError("Source has changed")
        if size and data.get("size") and list(size) != data["size"]:
            raise ValueError("Resolution has changed")
        cal = Calibration(data["image_points"])
        if size:
            cal.check_frame(*size)
        cal.color = data.get("color")
        return cal
