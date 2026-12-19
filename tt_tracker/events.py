"""Infer shots and table contacts from accepted, timestamped observations."""

from collections import deque

import numpy as np

from . import config

FIT_WINDOW = 4


def zone_of(table_x: float) -> str:
    d = abs(table_x - config.NET_X)
    return "short" if d < 0.45 else "mid" if d < 0.95 else "long"


class EventEngine:
    def __init__(self, calib=None):
        self.calib = calib
        self.shots = [0, 0]
        self.bounces = []  # table x, y, landing side
        self.rallies = []
        self.zones = dict.fromkeys(config.ZONE_NAMES, 0)
        self.top_speed = self.last_hit_speed = 0.0
        self.inferred_openers = 0
        self.frames = self.detected = 0
        self._last_seen = None
        self._clear_rally()
        self._clear_motion()

    def _clear_rally(self):
        self.rally_active = False
        self.rally_hits = self.rally_bounces = 0
        self.rally_start_t = None
        self._rally_peak = 0.0
        self._last_side = None

    def _clear_motion(self):
        self._dets = deque(maxlen=5)
        self._speeds = deque(maxlen=3)
        self._vx_sign = self._flips = 0
        self._still_since = None
        self.last_speed = 0.0

    def _velocity(self):
        # Linear least-squares slope, using actual sample times.
        pts = np.array(self._dets)[-FIT_WINDOW:]
        times = pts[:, 2] - pts[0, 2]
        times -= times.mean()
        return (times @ pts[:, :2]) / (times @ times)

    def _shot(self, side, t, inferred=False):
        events = []
        if not self.rally_active:
            self.rally_start_t = t
            self.rally_active = True
            events.append(("serve", side))  # legacy name for rally start
        self.inferred_openers += int(inferred)
        self._last_side = side
        self.rally_hits += 1
        self.shots[side] += 1
        self.last_hit_speed = self.last_speed
        events.append(("hit", side, self.last_speed))
        return events

    def _bounce(self, axis, normal, mpp):
        # Use the ball's bottom at the observed low point. Projecting a
        # later, airborne center through the homography biases both axes.
        before, a, b, c, d = self._dets
        incoming = np.subtract(b[:2], a[:2])
        outgoing = np.subtract(c[:2], b[:2])
        if (incoming @ normal * mpp < 0.12 * (b[2] - a[2])
                or outgoing @ normal * mpp > -0.12 * (c[2] - b[2])
                or (incoming @ axis) * (np.subtract(a[:2], before[:2]) @ axis) <= 0
                or (incoming @ axis) * (outgoing @ axis) <= 0
                or (incoming @ axis) * (np.subtract(d[:2], c[:2]) @ axis) <= 0):
            return None
        contact = b[:2] + normal * b[3]
        xy = self.calib.image_to_table(*contact)
        if not self.calib.on_table(xy, config.BOUNCE_TABLE_MARGIN_M):
            return None
        x, y = map(float, np.clip(xy, 0, [config.TABLE_LENGTH, config.TABLE_WIDTH]))
        side = int(x >= config.NET_X)
        zone = zone_of(x)
        self.bounces.append((x, y, side))
        self.zones[zone] += 1
        if self.rally_active:
            self.rally_bounces += 1
        return ("bounce", side, zone, (x, y))

    def step(self, det_pos, t, radius=8.0):
        """Return events for one frame. Time is in seconds of play."""
        self.frames += 1
        events = []
        gap = t - self._last_seen if self._last_seen is not None else 0
        if self.rally_active and gap >= config.RALLY_END_SECONDS:
            event = self.end(self._last_seen)
            if event:
                events.append(event)
        if gap >= 0.14 and self._dets:
            self._clear_motion()
        if det_pos is None:
            self.last_speed = 0.0
            return events

        self.detected += 1
        x, y = det_pos
        if self._dets:
            lx, ly, lt, _ = self._dets[-1]
            if t <= lt or np.hypot(x - lx, y - ly) > max(90, 5400 * (t - lt)):
                self._clear_motion()
        self._last_seen = t
        self._dets.append((x, y, t, radius))
        if len(self._dets) < 2:
            return events

        # Apparent size estimates image-plane speed, including in flight.
        r = np.median([p[3] for p in self._dets])
        mpp = config.BALL_DIAMETER_M / (2 * max(3, r))
        velocity = self._velocity() * mpp
        self.last_speed = float(np.linalg.norm(velocity))
        self._speeds.append(self.last_speed)
        if len(self._speeds) == 3:
            peak = float(np.median(self._speeds))
            if peak <= 60:
                self.top_speed = max(self.top_speed, peak)
                if self.rally_active:
                    self._rally_peak = max(self._rally_peak, peak)

        if self.last_speed < config.RALLY_END_STILL_MPS:
            if self._still_since is None:
                self._still_since = t
            if t - self._still_since >= config.STILL_SECONDS:
                event = self.end(self._still_since)
                if event:
                    events.append(event)
                self._clear_motion()
                return events
        else:
            self._still_since = None

        if self.calib is None:
            return events
        # Resolve camera roll before testing direction. Only contacts are
        # projected through the table plane, never an airborne hit.
        axis = self.calib.axis
        vx = velocity @ axis
        sign = 1 if vx > 0.05 else -1 if vx < -0.05 else 0
        distance = (np.array([x, y]) - self.calib.center) @ axis
        if sign and sign != self._vx_sign and self._vx_sign:
            self._flips += 1
            if self._flips >= config.HIT_CONFIRM_FRAMES and abs(vx) > config.MIN_HIT_SPEED_MPS:
                side = int(sign < 0)
                if -sign * distance * mpp > config.NET_MARGIN_M and side != self._last_side:
                    events.extend(self._shot(side, t))
                self._vx_sign = sign
                self._flips = 0
        else:
            self._flips = 0
            if sign:
                self._vx_sign = sign

        # The opening stroke has no incoming track. Infer it only from
        # sustained travel toward the net starting in an outer quarter.
        if (not self.rally_active and len(self._dets) >= FIT_WINDOW
                and abs(vx) > config.MIN_HIT_SPEED_MPS):
            path = (np.array(self._dets)[:, :2] - self.calib.center) @ axis
            if (-sign * path[0] > self.calib.length_px / 4
                    and np.all(sign * np.diff(path) > 0)
                    and abs(path[-1] - path[0]) * mpp > 0.06):
                events.extend(self._shot(int(sign < 0), self._dets[0][2], inferred=True))
                self._rally_peak = min(self.top_speed, float(np.median(self._speeds)))

        if len(self._dets) == 5:
            bounce = self._bounce(axis, self.calib.normal, mpp)
            if bounce:
                events.append(bounce)
        return events

    def end(self, t):
        if not self.rally_active:
            return None
        summary = {
            "hits": self.rally_hits, "bounces": self.rally_bounces,
            "duration": max(0.0, min(t, self._last_seen) - self.rally_start_t),
            "peak_mps": self._rally_peak,
        }
        self.rallies.append(summary)
        self._clear_rally()
        self._clear_motion()
        return ("rally_end", summary)

    def stats(self) -> dict:
        hits = [r["hits"] for r in self.rallies]
        return {
            "shots_left": self.shots[0], "shots_right": self.shots[1],
            "bounces": len(self.bounces), "rallies": len(hits),
            "longest_rally": max(hits, default=0),
            "avg_rally": sum(hits) / len(hits) if hits else 0.0,
            "top_speed_mps": self.top_speed, "speed_mps": self.last_speed,
            "current_rally_hits": self.rally_hits,
            "inferred_openers": self.inferred_openers,
            "zones": self.zones.copy(),
            "tracked_frames": self.detected, "frames": self.frames,
        }

    def snapshot(self, full=False):
        return dict(self.stats(), placements=self.bounces[:] if full else self.bounces[-100:],
                    history=self.rallies[:] if full else self.rallies[-20:])
