"""Run with python -m unittest discover -s tests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from main import Demo
from tt_tracker.calibration import Calibration, Calibrator, order_corners, suggest_table
from tt_tracker.detector import BallDetector
from tt_tracker.events import EventEngine
from tt_tracker.tracker import BallTracker
from tt_tracker.web import save_report

CORNERS = np.array([[180, 420], [1100, 420], [1180, 500], [100, 500]], float)


class SetupTests(unittest.TestCase):
    def test_calibrate_from_preview(self):
        frame = Demo().read()[1]
        cal = suggest_table(frame)
        np.testing.assert_allclose(cal.image_points, CORNERS, atol=10)
        picker = Calibrator()
        picker.points = cal.image_points[[2, 1, 3, 0]].tolist()
        preview, checked = picker.preview(frame, "white")
        self.assertLess(preview.shape[1], frame.shape[1])
        np.testing.assert_allclose(checked.image_points, cal.image_points)

    def test_reject_bad_geometry(self):
        for points in (np.zeros((4, 2)), CORNERS[[2, 1, 0, 3]], CORNERS * np.nan,
                       order_corners([[0, 1], [700, 1], [1, 2], [700, 2]])):
            with self.assertRaises(ValueError):
                Calibration(points)
        with self.assertRaises(ValueError):
            Calibration(CORNERS).check_frame(640, 480)

    def test_saved_setup_and_legacy(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'cal.json'
            path.write_text(json.dumps(dict(image_points=CORNERS.tolist())))
            cal = Calibration.load(path, (1280, 720), "0")
            cal.save(path, (1280, 720), "0", "white")
            self.assertEqual(Calibration.load(path, (1280, 720), "0").color, "white")
            with self.assertRaises(ValueError):
                Calibration.load(path, (1920, 1080), "0")
            with self.assertRaises(ValueError):
                Calibration.load(path, (1280, 720), "1")


class TrackingTests(unittest.TestCase):
    def test_fast_white_ball_and_outlier(self):
        tr, detector = BallTracker(), BallDetector("white")
        def step(i, x):
            frame = np.zeros((200, 1100, 3), np.uint8)
            cv2.circle(frame, (x, 100), 9, (255, 255, 255), -1)
            return tr.observe(detector, frame, i / 30, 1 / 30)

        self.assertIsNone(step(0, 60))
        for i in range(1, 6):
            self.assertIsNotNone(step(i, 60 + 80 * i))
        self.assertIsNone(step(6, 1000))
        for i in range(7, 21):
            self.assertIsNone(step(i, 1000))
        self.assertIsNone(tr.position())

    def test_contact_point_with_camera_roll(self):
        for angle in (0, .18, -.18):
            rot = cv2.getRotationMatrix2D((640, 360), np.degrees(angle), 1.0)
            def rotate(points):
                return np.array(points) @ rot[:, :2].T + rot[:, 2]
            engine = EventEngine(Calibration(rotate(CORNERS)))
            for i, y in enumerate([425, 438, 451, 440, 431]):
                engine.step(rotate([800 + 20 * i, y]), i / 60, 9)
            self.assertEqual(len(engine.bounces), 1)
            np.testing.assert_allclose(engine.bounces[0][:2],
                                       Calibration(CORNERS).image_to_table(840, 460), atol=.001)
            self.assertEqual(engine.rally_bounces, 0)

    def test_paddle_return_is_not_a_bounce(self):
        engine = EventEngine(Calibration(CORNERS))
        for i, p in enumerate([(210, 432), (190, 440), (200, 451), (220, 440), (240, 431)]):
            engine.step(p, i / 60, 9)
        self.assertFalse(engine.bounces)

    def test_speed_and_loss_are_time_based(self):
        for fps in (30, 60, 120):
            engine = EventEngine(Calibration(CORNERS))
            for i in range(fps // 4 + 1):
                engine.step((170 + 1200 * i / fps, 320), i / fps, 8)
            self.assertAlmostEqual(engine.top_speed, 3)
            self.assertEqual(engine.shots, [1, 0])
            engine.step(None, .56)
            self.assertTrue(engine.rally_active)
            engine.step(None, .62)
            self.assertAlmostEqual(engine.rallies[0]["duration"], (fps // 4) / fps)
            self.assertEqual(engine.last_speed, 0)
            engine.step((950, 430), .7)
            engine.step((930, 400), .73)
            self.assertFalse(engine.bounces)
            self.assertFalse(engine.rally_active)

    def test_demo_pipeline(self):
        source, tr, detector = Demo(), BallTracker(), BallDetector()
        engine = EventEngine(Calibration(CORNERS))
        for i in range(len(source.points)):
            _, frame = source.read()
            det = tr.observe(detector, frame, i / 60, 1 / 60)
            engine.step((det.x, det.y) if det else None, i / 60, tr.radius)
        engine.end(10)
        self.assertEqual([r['hits'] for r in engine.rallies], [6, 3, 2])
        self.assertEqual(engine.inferred_openers, 3)
        self.assertEqual(len(engine.bounces), 10)
        self.assertEqual(sum(engine.zones.values()), 10)

    def test_offline_report_contains_full_history(self):
        engine = EventEngine()
        engine.rallies = [dict(hits=i) for i in range(25)]
        self.assertEqual(len(engine.snapshot()['history']), 20)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'recap.html'
            save_report(path, engine.snapshot(full=True))
            page = path.read_text()
            self.assertNotIn('/*snapshot*/null', page)
            self.assertEqual(page.count('"hits":'), 25)


if __name__ == "__main__":
    unittest.main()
