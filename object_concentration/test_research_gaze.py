"""Фиксация, качество и кандидаты событий. Без камеры, окна и модели."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from object_concentration import exercise_eyes as eyes
from object_concentration import research_gaze as gaze


def _trial(rows, *, tracker="mediapipe", stimulus=None, name="fixation_before"):
    return {
        "name": name,
        "meta": {"width": 800, "height": 600, "tracker": tracker, "analysis": {"gaze_gap_ms": 150},
                 "equipment": {}, "synthetic": True, "status": "completed"},
        "physics": [], "display": [], "gaze": rows, "controls": [], "raw": [],
        "stimulus": stimulus or [], "events": [],
    }


def _fix(time, x, y, **extra):
    row = dict(time_ms=time, block_id=1, segment=1, gaze_x=x, gaze_y=y,
               gaze_valid=True, blink=False)
    row.update(extra)
    return row


def _landmarks():
    points = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    points[468] = SimpleNamespace(x=0.40, y=0.42, z=0.0)
    points[473] = SimpleNamespace(x=0.61, y=0.43, z=0.0)
    points[234] = SimpleNamespace(x=0.30, y=0.50, z=-0.02)
    points[454] = SimpleNamespace(x=0.70, y=0.52, z=0.01)
    points[10] = SimpleNamespace(x=0.50, y=0.20, z=-0.01)
    points[152] = SimpleNamespace(x=0.50, y=0.80, z=0.02)
    return points


class EyesResearchTests(unittest.TestCase):
    def setUp(self):
        self.cv2 = Mock()
        self.camera = Mock()
        self.backend = Mock()
        for name, result in (("import_cv2", self.cv2), ("open_camera", self.camera),
                             ("_open_landmarker", self.backend)):
            mock = patch.object(eyes.track, name, return_value=result)
            mock.start()
            self.addCleanup(mock.stop)

    def _capture(self, research):
        device = eyes.Eyes(research=research)
        self.addCleanup(device.close)
        device._mapping = eyes.track.identity_map(101, 101)
        now = {"t": 0}

        def read():
            now["t"] += 100
            if now["t"] > 200:
                device._stop.set()
            frame = Mock()
            frame.shape = (480, 640, 3)
            return True, frame

        self.camera.read.side_effect = read
        self.cv2.cvtColor.side_effect = lambda frame, code: frame
        self.backend.landmarks.return_value = _landmarks()
        sample = eyes.track.TrackSample((0.3, 0.5), 0.8, 0.11, False)
        with patch.object(eyes, "perf_counter_ns", lambda: now["t"]), \
                patch.object(eyes.track, "_landmark_sample", return_value=sample):
            device.start()
            device._thread.join(1)
            device.close()
        return device.drain()

    def test_default_row_has_no_research_keys(self):
        rows = self._capture(False)
        self.assertTrue(rows)
        self.assertNotIn("left_eye_x", rows[0])
        self.assertNotIn("head_yaw", rows[0])
        self.assertEqual(rows[0]["gaze_x"], 30)

    def test_research_row_keeps_raw_eyes_and_head(self):
        rows = self._capture(True)
        self.assertTrue(rows)
        row = rows[0]
        self.assertEqual(row["gaze_x"], 30)
        self.assertAlmostEqual(row["left_eye_x"], 0.40)
        self.assertAlmostEqual(row["right_eye_y"], 0.43)
        self.assertAlmostEqual(row["head_x"], 0.50)
        self.assertIsNotNone(row["head_roll"])
        self.assertIsNotNone(row["head_yaw"])
        self.assertTrue(row["frame_ok"])


class FixationTests(unittest.TestCase):
    def test_stable_fixation_metrics_and_json(self):
        rows = [_fix(t, 400 + (t % 7) * 0.2, 300 - (t % 5) * 0.1) for t in range(0, 800, 8)]
        stimulus = [dict(time_ms=0, block_id=1, kind="fixation", x=400, y=300)]
        original = [dict(row) for row in rows]
        result = gaze.analyze_gaze(_trial(rows, stimulus=stimulus))
        self.assertEqual(rows, original)
        json.dumps(result, allow_nan=False)
        metrics = result["metrics"]
        for key in ("valid_pct", "rms_px", "mad_x_px", "mad_y_px", "bcea_px2",
                    "mean_error_px", "sd_x_px", "rms_s2s_px", "dispersion_px", "path_px"):
            self.assertIsNotNone(metrics[key], key)
        self.assertGreater(metrics["valid_pct"], 99)
        self.assertLess(metrics["mean_error_px"], 3)
        self.assertEqual(result["series"][0]["block_id"], 1)
        self.assertIn("dx_px", result["series"][0])
        self.assertIsNone(metrics["candidate_count"])
        self.assertTrue(any("микросаккад" in note for note in result["notes"]))
        self.assertFalse(result["suitability"]["suitable"])
        self.assertEqual(result["events"], [])

    def test_gap_and_blink_are_not_bridged(self):
        rows = [_fix(t, 100, 100) for t in range(0, 400, 10)]
        rows.append(_fix(410, 100, 100, blink=True, gaze_valid=False))
        rows.extend(_fix(t, 180, 100) for t in range(420, 820, 10))
        result = gaze.analyze_gaze(_trial(rows, stimulus=[
            dict(time_ms=0, block_id=1, kind="fixation", x=100, y=100)]))
        self.assertEqual(result["metrics"]["fixation_count"], 2)
        times = [item["time_ms"] for item in result["series"]]
        self.assertNotIn(410, times)
        self.assertLess(result["quality"]["valid_pct"], 100)

    def test_exit_and_recovery(self):
        rows = [_fix(t, 200, 200) for t in range(0, 300, 10)]
        rows.extend(_fix(t, 260, 200) for t in range(300, 360, 10))
        rows.extend(_fix(t, 200, 200) for t in range(360, 700, 10))
        result = gaze.analyze_gaze(_trial(rows, stimulus=[
            dict(time_ms=0, block_id=1, kind="fixation", x=200, y=200)]))
        self.assertGreaterEqual(result["metrics"]["exit_count"], 1)
        self.assertGreaterEqual(result["metrics"]["recovery_count"], 1)
        self.assertIsNotNone(result["metrics"]["recovery_ms"])

    def test_empty_trial(self):
        result = gaze.analyze_gaze(_trial([]))
        self.assertIsNone(result["metrics"]["rms_px"])
        self.assertEqual(result["series"], [])
        json.dumps(result, allow_nan=False)


class ExternalTests(unittest.TestCase):
    def _record(self, kind):
        rows = []
        for i in range(0, 900):
            t = i * 2.0  # 500 Гц, фактическая сетка
            x = 300 + 0.15 * math.sin(i / 7)
            y = 220 + 0.15 * math.cos(i / 9)
            if kind == "micro" and 400 <= i <= 408:
                x += (i - 400) * 1.2
            if kind == "micro" and i > 408:
                x += 9.6
            if kind == "swj" and 300 <= i <= 306:
                x += (i - 300) * 1.5
            if kind == "swj" and 307 <= i <= 360:
                x += 9.0
            if kind == "swj" and 361 <= i <= 367:
                x += 9.0 - (i - 360) * 1.5
            if kind == "drift":
                x += i * 0.02
            if kind == "osc":
                x += 3.0 * math.sin(2 * math.pi * i / 40)
            rows.append(dict(time_ms=t, block_id=1, segment=1,
                             left_x=x, left_y=y, right_x=x + 0.2, right_y=y - 0.1,
                             left_valid=True, right_valid=True,
                             gaze_x=x + 0.1, gaze_y=y - 0.05, gaze_valid=True, blink=False,
                             head_x=0.5, head_y=0.5))
        return rows

    def test_import_keeps_time_and_missing_eye(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "time_s", "left_x", "left_y", "right_x", "right_y", "right_valid"])
                writer.writeheader()
                writer.writerow(dict(time_s="0.000", left_x="10", left_y="11",
                                     right_x="12", right_y="13", right_valid="1"))
                writer.writerow(dict(time_s="0.004", left_x="10.5", left_y="11",
                                     right_x="", right_y="", right_valid="0"))
            rows = gaze.import_binocular(path)
        self.assertEqual([row["time_ms"] for row in rows], [0.0, 4.0])
        self.assertTrue(rows[0]["gaze_valid"])
        self.assertFalse(rows[1]["right_valid"])
        self.assertAlmostEqual(rows[1]["gaze_x"], 10.5)
        json.dumps(rows, allow_nan=False)

    def test_webcam_like_rate_is_not_suitable(self):
        rows = self._record("micro")[::20]
        report = gaze.assess_recording(rows, {"tracker": "external"})
        self.assertFalse(report["suitability"]["suitable"])
        result = gaze.analyze_gaze(_trial(rows, tracker="external"))
        self.assertEqual(result["events"], [])

    def test_microsaccade_and_swj_candidates(self):
        micro = gaze.analyze_gaze(_trial(self._record("micro"), tracker="external"))
        self.assertTrue(micro["suitability"]["suitable"], micro["suitability"]["reasons"])
        kinds = {event["kind"] for event in micro["events"]}
        self.assertIn("fast_event", kinds)
        self.assertIn("microsaccade", kinds)
        event = next(item for item in micro["events"] if item["kind"] == "microsaccade")
        for key in ("time_ms", "duration_ms", "amplitude_px", "peak_px_s", "direction_deg", "confidence"):
            self.assertIsNotNone(event[key], key)
        self.assertTrue(event["candidate"])
        swj = gaze.analyze_gaze(_trial(self._record("swj"), tracker="external"))
        self.assertIn("swj", {event["kind"] for event in swj["events"]})
        json.dumps(swj, allow_nan=False)

    def test_drift_and_small_oscillation(self):
        drift = gaze.analyze_gaze(_trial(self._record("drift"), tracker="external"))
        self.assertIn("drift", {event["kind"] for event in drift["events"]})
        osc = gaze.analyze_gaze(_trial(self._record("osc"), tracker="external"))
        self.assertIn("oscillation", {event["kind"] for event in osc["events"]})
        self.assertTrue(all(event["kind"] != "tremor" for event in osc["events"]))

    def test_mediapipe_never_emits_candidates(self):
        result = gaze.analyze_gaze(_trial(self._record("micro"), tracker="mediapipe"))
        self.assertEqual(result["events"], [])
        self.assertFalse(result["suitability"]["suitable"])


if __name__ == "__main__":
    unittest.main()
