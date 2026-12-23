"""Проверки на словарях и имитации камеры, без устройства, окна и модели."""

import json
import math
import sys
import unittest
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

from object_concentration import exercise_eyes as eyes


GEOMETRY = dict(target_x=100, target_y=50, gap_width=20, gap_height=12,
                bar_height=4, object_width=12, object_height=8)
PHYSICS = [dict(block_id=1, time_ms=0, object_x=0, object_y=50)]


def _row(t, x=0, y=50, block=1, segment=0, valid=True, blink=False):
    return dict(time_ms=t, block_id=block, segment=segment, gaze_x=x, gaze_y=y,
                gaze_valid=valid, blink=blink)


class AnnotationTests(unittest.TestCase):
    def test_constant_and_empty(self):
        eyes.annotate_gaze([], [], {}, {})
        rows = [_row(t) for t in (0, 23, 80, 100)]
        eyes.annotate_gaze(rows, PHYSICS, GEOMETRY, {})
        self.assertEqual([r["gaze_speed_px_s"] for r in rows], [None, 0, 0, 0])
        for r in rows:
            self.assertEqual(r["fixation_id"], 1)
            self.assertEqual(r["fixation_duration_ms"], 100)
            self.assertTrue(r["on_object"])
            self.assertFalse(r["on_target"])
            self.assertIsNone(r["gaze_speed_deg_s"])
        # Повторная разметка с более строгим порогом не сохраняет старых меток.
        eyes.annotate_gaze(rows, PHYSICS, GEOMETRY, {"fixation_min_ms": 101})
        self.assertTrue(all(r["fixation_id"] is None for r in rows))

    def test_irregular_timestamps_and_raw_coordinates(self):
        rows = [_row(0), _row(20, 6, 58), _row(100, 11, 54)]
        for r in rows:
            r["processed_ms"] = 200
        eyes.annotate_gaze(rows, [], {}, {"gaze_alpha": 0.5, "fixation_speed_px_s": 249,
                                         "fixation_min_ms": 80})
        self.assertEqual((rows[1]["gaze_x"], rows[1]["gaze_y"]), (6, 58))
        self.assertEqual((rows[1]["filtered_x"], rows[1]["filtered_y"]), (3, 54))
        self.assertEqual(rows[1]["gaze_speed_px_s"], 250)
        self.assertEqual(rows[2]["gaze_speed_px_s"], 50)
        self.assertEqual([r["fixation_id"] for r in rows], [None, 1, 1])
        self.assertEqual(rows[2]["fixation_duration_ms"], 80)

    def test_invalid_blink_and_missing(self):
        for lost in (_row(120, valid=False), _row(120, blink=True), _row(120, None),
                     _row(120, y=math.nan), _row(120, x=math.inf)):
            with self.subTest(lost=lost):
                rows = [_row(0), _row(100), lost, _row(130, 100), _row(230, 100)]
                eyes.annotate_gaze(rows, PHYSICS, GEOMETRY, {})
                self.assertFalse(lost["gaze_valid"])
                self.assertIsNone(lost["filtered_x"])
                self.assertIsNone(lost["gaze_speed_px_s"])
                self.assertEqual([r["fixation_id"] for r in rows], [1, 1, None, 2, 2])
                self.assertEqual(rows[3]["filtered_x"], 100)
                self.assertIsNone(rows[3]["transition_ms"])
                self.assertIsNone(rows[3]["gaze_speed_px_s"])

    def test_pauses_blocks_gaps_and_time_reversal(self):
        physics = PHYSICS + [dict(PHYSICS[0], block_id=2)]
        for start, kw in ((110, {"segment": 1}), (110, {"block": 2}), (100, {}),
                          (90, {}), (251, {})):
            with self.subTest(start=start, kw=kw):
                rows = [_row(0), _row(100), _row(start, 100, **kw), _row(start+100, 100, **kw)]
                eyes.annotate_gaze(rows, physics, GEOMETRY, {"gaze_alpha": 1})
                self.assertEqual([r["fixation_id"] for r in rows], [1, 1, 2, 2])
                self.assertIsNone(rows[2]["gaze_speed_px_s"])
                self.assertIsNone(rows[2]["transition_ms"])

    def test_transitions_and_overlap(self):
        rows = [_row(0), _row(10), _row(30, 50), _row(50, 100, 60), _row(100),
                _row(120, 100), _row(150, 100)]
        physics = PHYSICS + [dict(PHYSICS[0], time_ms=120, object_x=100),
                             dict(PHYSICS[0], time_ms=150)]
        eyes.annotate_gaze(rows, physics, GEOMETRY, {"gaze_alpha": 1, "fast_speed_px_s": 2500})
        self.assertEqual([r["transition_ms"] for r in rows], [None, None, None, 40, 50, None, None])
        self.assertTrue(rows[2]["fast_shift"])
        self.assertFalse(rows[4]["fast_shift"])
        self.assertEqual(rows[3]["gaze_distance_target"], 10)
        self.assertTrue(rows[5]["on_object"] and rows[5]["on_target"])

    def test_no_future_or_cross_block_physics(self):
        physics = [dict(PHYSICS[0], time_ms=50), dict(PHYSICS[0], time_ms=50, block_id=2, object_x=50)]
        rows = [_row(49), _row(50), _row(50, block=2)]
        eyes.annotate_gaze(rows, physics, GEOMETRY, {})
        self.assertEqual([r["gaze_distance_object"] for r in rows], [None, 0, 50])
        self.assertEqual([r["on_object"] for r in rows], [False, True, False])

    def test_visual_angle_needs_observer_geometry(self):
        config = dict(gaze_alpha=1, screen_width_px=200, screen_height_px=100,
                      screen_width_mm=400, screen_height_mm=200)
        rows = [_row(0, 100), _row(100, 150)]
        eyes.annotate_gaze(rows, [], {}, config)
        self.assertIsNone(rows[1]["gaze_speed_deg_s"])
        eyes.annotate_gaze(rows, [], {}, dict(config, viewing_distance_mm=100))
        self.assertAlmostEqual(rows[1]["gaze_speed_deg_s"], 450)

    def test_bad_config(self):
        for config in ({"gaze_alpha": 0}, {"fixation_min_ms": -1}, {"gaze_gap_ms": math.nan}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                eyes.annotate_gaze([_row(0)], [], {}, config)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.cv2 = Mock()
        self.camera = Mock()
        self.backend = Mock()
        self.device = eyes.Eyes()
        for name, result in (("import_cv2", self.cv2), ("open_camera", self.camera),
                             ("_open_landmarker", self.backend)):
            mock = patch.object(eyes.track, name, return_value=result)
            mock.start()
            self.addCleanup(mock.stop)
        self.addCleanup(self.device.close)

    def test_capture_clock_and_single_delivery(self):
        main = get_ident()
        self.device._mapping = eyes.track.identity_map(101, 101)
        now = 10

        def read():
            nonlocal now
            self.assertNotEqual(get_ident(), main)
            now += 100
            return True, object()

        def convert(frame, code):
            nonlocal now
            now += 5
            return [1]

        def infer(frame):
            nonlocal now
            now += 15
            if now > 200:
                self.device._stop.set()
                return None
            return object()

        self.camera.read.side_effect = read
        self.cv2.cvtColor.side_effect = convert
        self.backend.landmarks.side_effect = infer
        sample = eyes.track.TrackSample((0.3, 0.5), 0.8, 0.11, False)
        with patch.object(eyes, "perf_counter_ns", lambda: now), \
                patch.object(eyes.track, "_landmark_sample", return_value=sample):
            self.device.start()
            self.device._thread.join(1)
            self.device.close()
        a, b = self.device.drain()
        self.assertEqual((a["capture_ns"], a["processed_ns"]), (110, 130))
        self.assertEqual((b["capture_ns"], b["processed_ns"]), (230, 250))
        self.assertEqual((a["gaze_x"], a["gaze_y"], a["quality"]), (30, 50, 1))
        self.assertIsNone(b["gaze_x"])
        self.assertFalse(b["gaze_valid"])
        self.assertIsNone(b["blink"])
        self.assertEqual(self.device.drain(), [])
        self.camera.release.assert_called_once()
        self.backend.close.assert_called_once()

    def test_disconnect(self):
        go = Event()
        self.camera.read.side_effect = lambda: (False, None) if go.wait(1) else (True, None)
        self.device.start()
        go.set()
        self.device._thread.join(2)
        rows = self.device.drain()
        self.assertTrue(rows)
        self.assertTrue(all(not r["gaze_valid"] for r in rows))
        with self.assertRaisesRegex(RuntimeError, "отключена"):
            self.device.drain()
        self.camera.release.assert_called_once()
        self.backend.close.assert_called_once()

    def test_open_failure(self):
        eyes.track.open_camera.side_effect = OSError("недоступна")
        with self.assertRaisesRegex(RuntimeError, "недоступна"):
            self.device.start()
        self.backend.close.assert_called_once()

    def test_invalid_samples_not_clamped(self):
        mapping = eyes.track.identity_map(101, 101)
        for x, blink in ((1.5, False), (0.4, True)):
            row = eyes._measurement(eyes.track.TrackSample((x, 0.4), 0.1, None, blink), mapping)
            self.assertFalse(row["gaze_valid"])
            self.assertEqual(row["quality"], 0)
            self.assertEqual(row["gaze_x"], 100*x)

    def test_calibration_and_late_frames(self):
        pygame = Mock()
        pygame.event.get.side_effect = lambda: [
            SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_SPACE)
        ]
        surface = Mock()
        surface.get_size.return_value = 1001, 501
        now = 0
        prompt = {"text": ""}

        def render(text, *_args):
            prompt["text"] = text
            return Mock(**{"get_rect.return_value": None})

        pygame.font.SysFont.return_value.render.side_effect = render

        def tick(fps):
            nonlocal now
            now += 200_000_000
            x, y = pygame.draw.circle.call_args.args[2]
            # До пробела человек ещё не подтвердил взгляд: эти кадры отбрасываются.
            point = (0.02, 0.02) if "пробел" in prompt["text"] else (x/1000, y/500)
            for sample, time in ((point, now), ((3, 4), now-5_000_000_000)):
                self.device._queue.put((sample, dict(blink=False, capture_ns=time, processed_ns=now)))

        pygame.time.Clock.return_value.tick.side_effect = tick
        with patch.dict(sys.modules, pygame=pygame), patch.object(eyes, "perf_counter_ns", lambda: now), \
                patch.object(self.device._thread, "is_alive", return_value=True):
            diagnostics = self.device.calibrate(surface)
        json.dumps(diagnostics, allow_nan=False)
        self.assertAlmostEqual(diagnostics["p90_error_px"], 0)
        self.device._queue.put((None, dict(capture_ns=now-1, processed_ns=now+10)))
        self.assertEqual(self.device.drain(), [])

    def test_failed_validation(self):
        points = [((x*1000, y*500), [(x, y)]) for x, y in eyes.CALIBRATION_FRACTIONS]
        with self.assertRaisesRegex(ValueError, "Неточная"):
            eyes._fit(points, [((800, 400), [(0, 0)])], 1001, 501)

    def test_escape(self):
        pygame = Mock()
        pygame.event.get.return_value = [SimpleNamespace(type=pygame.KEYDOWN, key=pygame.K_ESCAPE)]
        surface = Mock()
        surface.get_size.return_value = 800, 600
        with patch.dict(sys.modules, pygame=pygame), \
                patch.object(self.device._thread, "is_alive", return_value=True), \
                self.assertRaises(eyes.CaptureAborted):
            self.device.calibrate(surface)


if __name__ == "__main__":
    unittest.main()
