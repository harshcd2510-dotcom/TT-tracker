#!/usr/bin/env python3
"""TT Tracker — guided camera setup, live analysis and session reports."""

import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from tt_tracker import config
from tt_tracker.calibration import Calibrator, Calibration
from tt_tracker.detector import BallDetector
from tt_tracker.events import EventEngine
from tt_tracker.overlay import Overlay
from tt_tracker.tracker import BallTracker

CALIB_FILE = "calibration.json"


def parse_args():
    p = argparse.ArgumentParser(description="Camera-based table tennis tracker")
    p.add_argument("--source", default="0",
                   help="camera index or video file path (default: 0)")
    p.add_argument("--ball-color", default=None,
                   choices=list(config.BALL_COLORS),
                   help="initial ball color")
    p.add_argument("--calibration", default=CALIB_FILE,
                   help="calibration JSON to load/save")
    p.add_argument("--table-corners", default=None,
                   help='"x1,y1,x2,y2,x3,y3,x4,y4" TL,TR,BR,BL image points - '
                        "skip interactive calibration")
    p.add_argument("--record", default=None, help="write annotated video here")
    p.add_argument("--web", type=int, default=None, metavar="PORT",
                   help="serve annotated feed + stats at http://localhost:PORT")
    p.add_argument("--loop", action="store_true",
                   help="loop a video-file source forever (demo mode)")
    p.add_argument("--no-display", action="store_true", help="headless mode")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--dashboard", action="store_true",
                   help="open live stats and the final report in your browser")
    p.add_argument("--report", type=Path, help="save an offline HTML session report")
    p.add_argument("--fps", type=int, help="request camera frame rate")
    p.add_argument("--demo", action="store_true", help="play a generated practice rally")
    return p.parse_args()


def default_calibration(w, h):
    """Guess: side view, table length horizontal across the frame."""
    pts = np.array([[0.04 * w, 0.42 * h], [0.96 * w, 0.42 * h],
                    [0.99 * w, 0.72 * h], [0.01 * w, 0.72 * h]],
                   dtype=np.float64)
    return Calibration(pts)


def setup(args, frame, camera):
    h, w = frame.shape[:2]
    color = args.ball_color or "orange"
    if args.table_corners:
        try:
            pts = np.array([float(v) for v in args.table_corners.split(",")])
            cal = Calibration(pts.reshape(4, 2))
            cal.check_frame(w, h)
        except ValueError as exc:
            raise SystemExit(f"Invalid --table-corners: {exc}") from exc
        return cal, color, "Manual"
    saved = None
    try:
        saved = Calibration.load(args.calibration, (w, h), args.source)
    except FileNotFoundError:
        pass
    except (ValueError, TypeError, OSError, np.linalg.LinAlgError) as exc:
        print(f"[setup] Ignoring saved calibration: {exc}")
    if saved and not args.ball_color and saved.color in config.BALL_COLORS:
        color = saved.color
    if args.no_display:
        if saved:
            return saved, color, "Saved"
        print("[setup] Using approximate table. Pass --table-corners for placement.")
        return default_calibration(w, h), color, "Estimated"
    result = Calibrator().run(frame, color, saved, camera)
    if not result:
        raise SystemExit("Setup cancelled")
    cal, color = result
    cal.save(args.calibration, (w, h), args.source, color)
    return cal, color, "Checked"


def player_motion(mask, net_x):
    if mask is None:
        return 0.0, 0.0
    nx = max(1, min(net_x, mask.shape[1] - 1))
    return tuple(min(1.0, cv2.countNonZero(half) * 30 / half.size)
                 for half in (mask[:, :nx], mask[:, nx:]))


class Demo:
    """Use the same CPU detector on synthetic frames, without a temporary file."""
    def __init__(self):
        from tools import make_synthetic_video as sim
        self.sim = sim
        rng = np.random.default_rng(0)
        geo = sim.build_geometry(1280, 720)
        self.background = sim.build_static(1280, 720, geo, rng)
        self.points = sim.generate_trajectory(600, rng, geo, 1280, 720)
        self.index = 0

    def read(self):
        if self.index == len(self.points):
            return False, None
        i = self.index
        self.index += 1
        return True, self.sim.render_frame(self.background, self.points[i], i, 1280, 720)


def main():
    args = parse_args()
    camera = not args.demo and args.source.isdigit()
    cap = writer = server = web = engine = None
    if args.demo:
        cap = Demo()
        args.table_corners = "180,420,1100,420,1180,500,100,500"
        args.ball_color = "orange"
        fps = 60
    else:
        cap = cv2.VideoCapture(int(args.source) if camera else args.source)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {args.source}. Check camera access or try --source 1 or --demo.")
        if camera:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            if args.fps:
                cap.set(cv2.CAP_PROP_FPS, args.fps)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 1 < fps <= 240:
            fps = 30

    try:
        for _ in range(12 if camera else 1):
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Cannot read source. Try --demo to check the installation.")
        h, w = frame.shape[:2]
        cal, color, quality = setup(args, frame, cap if camera else None)
        if args.web or args.dashboard:
            from tt_tracker.web import _State, make_server
            web = _State()
            server = make_server(web, args.web or 0)
            url = f"http://127.0.0.1:{server.server_port}"
            print(f"[web] {url}")
            if args.dashboard:
                import webbrowser
                webbrowser.open(url)
        if args.record:
            writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not writer.isOpened():
                raise SystemExit(f"Cannot record to {args.record}")
        detector, tracker = BallDetector(color), BallTracker()
        engine, overlay = EventEngine(cal), Overlay(cal)
        paused = False
        previous = None
        elapsed = 0.0
        rate = fps
        read_next = camera
        print(f"[tt] {w}x{h} / {fps:.1f} fps / {color} / {quality} table")
        while True:
            start = time.perf_counter()
            if not paused:
                if read_next:
                    ok, frame = cap.read()
                    if not ok:
                        if not args.loop or camera:
                            break
                        if args.demo:
                            cap.index = 0
                        elif not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                            break
                        ok, frame = cap.read()
                        if not ok:
                            break
                        engine.end(elapsed)
                        tracker, detector, overlay = BallTracker(), BallDetector(color), Overlay(cal)
                read_next = True
                now = time.perf_counter()
                dt = now - previous if camera and previous is not None else 1 / fps
                previous = now
                elapsed += dt
                rate = 0.9 * rate + 0.1 / max(dt, .001)
                det = tracker.observe(detector, frame, elapsed, dt)
                pos = (det.x, det.y) if det else None
                for event in engine.step(pos, elapsed, tracker.radius):
                    overlay.event(event, elapsed)
                motion = player_motion(detector.fg_motion, cal.net_image_x())
                annotated = overlay.draw(frame.copy(), tracker, engine, rate, motion, pos, elapsed)
                if writer is not None:
                    writer.write(annotated)
                if web:
                    web.push_frame(annotated, dict(engine.snapshot(), elapsed=elapsed,
                                   fps=rate, calibration=quality, demo=args.demo, ball=color,
                                   tracking=det is not None))
                if not args.no_display:
                    cv2.imshow("TT Tracker", annotated)

            delay = 0 if camera else 1 / fps - (time.perf_counter() - start)
            if args.no_display:
                if web and delay > 0:
                    time.sleep(delay)
                continue
            key = cv2.waitKey(50 if paused else max(1, round(delay * 1000))) & 0xff
            if key in (ord("q"), 27) or cv2.getWindowProperty("TT Tracker", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
                previous = None
            elif key == ord("r"):
                elapsed = 0.0
                engine, overlay = EventEngine(cal), Overlay(cal)
                tracker, detector = BallTracker(), BallDetector(color)
            elif key == ord("c"):
                result = Calibrator().run(frame, color, cal, cap if camera else None)
                previous = None
                if result:
                    cal, color = result
                    if not args.demo:
                        cal.save(args.calibration, (w, h), args.source, color)
                    quality = "Checked"
                    engine.end(elapsed)
                    engine.calib = cal
                    tracker, detector, overlay = BallTracker(), BallDetector(color), Overlay(cal)
    except KeyboardInterrupt:
        if engine is None:
            return
    finally:
        if not args.demo:
            cap.release()
        if writer is not None:
            writer.release()
        if server:
            server.shutdown()
            server.server_close()
        if not args.no_display:
            cv2.destroyAllWindows()

    engine.end(elapsed)
    print("\n=== session summary ===")
    for key, value in engine.stats().items():
        print(f"  {key}: {value:.1f}" if isinstance(value, float) else f"  {key}: {value}")
    if args.report or not args.no_display or web:
        from tt_tracker.web import save_report
        path = args.report or Path("reports") / datetime.now().strftime("session-%Y%m%d-%H%M%S.html")
        save_report(path, dict(engine.snapshot(full=True), elapsed=elapsed, fps=rate,
                               calibration=quality, demo=args.demo, ball=color))
        print(f"[report] {path.resolve()}")
        if args.dashboard:
            webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
