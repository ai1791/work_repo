import codecs
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from object_concentration.exercise_storage import Recorder, build_timeline, load_session, save_results


def sample(ms, block=1, **values):
    return {"time_ms": ms, "block_id": block, "feedback_enabled": block == 1, **values}


class RecorderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "сеанс"

    def record(self, metadata=None):
        recorder = Recorder(self.path, metadata or {})
        self.addCleanup(recorder.close, "interrupted")
        return recorder

    def test_all_streams_round_trip(self):
        metadata = {
            "width": 800, "height": 600, "block_seconds": 60, "order": "ABBA",
            "seed": 0, "synthetic": False, "tracker": "камера", "input": "keyboard",
            "geometry": {"target_x": 400, "target_y": 300, "gap_width": 42,
                         "gap_height": 60, "object_width": 30, "object_height": 40, "bar_height": 8},
            "analysis": {"window_ms": 500, "step_ms": 50, "threshold": 0.7,
                         "sustain_ms": 1000, "weights": [0.5, 0.3, 0.2]},
        }
        rows = {
            "physics": sample(
                0, object_x=1.5, object_y=2, target_x=400, target_y=300, velocity_x=-2, velocity_y=0,
                disturbance_x=0, disturbance_y=3, distance_to_target=10, object_inside=False,
                highlight_active=False, disturbance_id=1, left_x=0, left_y=0, right_x=0, right_y=0,
            ),
            "controls": sample(
                0.25, hand="left", x=-0.5, y=0, input_event="press", input_received_time_ms=0.25,
                input_applied_time_ms=2, input_latency_ms=1.75, opposes=True, toward_target=False,
            ),
            "gaze": sample(
                1, segment=2, capture_ns=2**60 + 1, processed_ns=2**60 + 3, processed_ms=5,
                gaze_x=50, gaze_y=52, gaze_valid=True, blink=False, openness=0.5, pupil=None,
                quality=1, filtered_x=50, filtered_y=51, gaze_speed_px_s=12.5, gaze_speed_deg_s=1.1,
                fast_shift=False, fixation_id=0, fixation_duration_ms=100, on_object=True, on_target=False,
                gaze_distance_object=12, gaze_distance_target=17, transition_ms=None,
            ),
            "events": sample(2, event="пауза", detail='Строка, "две"\r\nещё одна'),
        }
        recorder = self.record(metadata)
        for name, row in rows.items():
            recorder.add(name, row)
            self.assertTrue((self.path / f"{name}.csv").read_bytes().startswith(codecs.BOM_UTF8))
        # Буферы сброшены даже у не закрытой сессии.
        meta, physics, controls, gaze, events = load_session(self.path)
        self.assertEqual(meta, {**metadata, "status": "recording"})
        self.assertEqual([physics, controls, gaze, events], [[row] for row in rows.values()])
        self.assertIs(type(physics[0]["time_ms"]), float)
        self.assertIs(type(physics[0]["disturbance_id"]), int)
        self.assertIs(physics[0]["object_inside"], False)
        self.assertIs(controls[0]["opposes"], True)
        self.assertIs(type(gaze[0]["capture_ns"]), int)
        self.assertIs(gaze[0]["fast_shift"], False)
        self.assertIsNone(gaze[0]["pupil"])
        recorder.close("completed")
        recorder.close("ignored")
        self.assertEqual(load_session(self.path)[0], {**metadata, "status": "completed"})
        self.assertNotIn("status", metadata)
        with self.assertRaises(RuntimeError):
            recorder.add("events", rows["events"])

    def test_new_directory_only(self):
        with self.assertRaises(FileExistsError):
            Recorder(self.path.parent, {})
        recorder = self.record()
        with self.assertRaises(ValueError):
            recorder.add("../physics", {})
        recorder.add("events", sample(0, event="start", detail="001"))
        recorder.close("interrupted")
        with self.assertRaises(FileExistsError):
            Recorder(self.path, {"status": "other"})
        meta, _, _, _, events = load_session(self.path)
        self.assertEqual(meta["status"], "interrupted")
        self.assertEqual(events[0]["detail"], "001")

    def test_truncated_multiline_event_at_every_byte(self):
        recorder = self.record()
        first = sample(0, event="start", detail=None)
        recorder.add("events", first)
        recorder.add("gaze", sample(0, gaze_valid=False))
        path = self.path / "events.csv"
        complete = path.read_bytes()
        recorder.add("events", sample(1, event="пауза", detail='два\nслова, "ё"'))
        recorder.close("interrupted")
        data = path.read_bytes()
        for stop in range(len(complete), len(data)):
            with self.subTest(stop=stop):
                path.write_bytes(data[:stop])
                _, _, _, gaze, events = load_session(self.path)
                self.assertEqual(events, [first])
                self.assertIs(gaze[0]["gaze_valid"], False)

    def test_missing_and_partial_headers(self):
        self.record().close("interrupted")
        (self.path / "physics.csv").unlink()
        (self.path / "controls.csv").write_bytes(b"\xef\xbb")
        (self.path / "events.csv").write_bytes(b"")
        self.assertEqual(load_session(self.path)[1:], ([], [], [], []))

    def test_invalid_complete_rows_are_not_silently_dropped(self):
        self.record().close("interrupted")
        path = self.path / "gaze.csv"
        for data in ("1,1,1", "1,1,maybe,2,3"):
            with self.subTest(data=data):
                path.write_text(f"time_ms,block_id,feedback_enabled,gaze_x,gaze_y\n{data}\n",
                                encoding="utf-8-sig")
                with self.assertRaises(ValueError):
                    load_session(self.path)

    def test_failed_metadata_replacement_preserves_initial_status(self):
        recorder = self.record({"status": "running"})
        recorder.add("events", sample(1, event="start"))
        with patch("object_concentration.exercise_storage.os.replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                recorder.close("completed")
        meta, _, _, _, events = load_session(self.path)
        self.assertEqual(meta["status"], "running")
        self.assertEqual(events[0]["event"], "start")
        self.assertEqual({p.name for p in self.path.iterdir() if p.name != ".session.lock"},
                         {"metadata.json", "events.csv", "physics.csv", "controls.csv", "gaze.csv"})

    def test_sync_failure_does_not_publish_completed_status_on_retry(self):
        recorder = self.record()
        with patch("object_concentration.exercise_storage.os.fsync", side_effect=OSError):
            with self.assertRaises(OSError):
                recorder.close("completed")
        recorder.close("completed")
        self.assertEqual(load_session(self.path)[0]["status"], "recording")

    def test_results_preserve_extra_columns_and_failed_export_leaves_files_intact(self):
        self.record().close("completed")
        timeline = build_timeline([], [], [sample(2, fixation_id=9, extra_metric=2.5)],
                                  [sample(1, event="старт")], [])
        metrics = {"periods": [[1, 2]], "comparison": {"summary": "нет данных"}, "valid_pct": None}
        save_results(self.path, timeline, metrics)
        table = self.path / "timeline.csv"
        summary = self.path / "metrics.json"
        self.assertTrue(table.read_bytes().startswith(codecs.BOM_UTF8))
        with table.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["source"] for row in rows], ["events", "gaze"])
        self.assertEqual(rows[0]["fixation_id"], "")
        self.assertEqual(rows[1]["fixation_id"], "9")
        self.assertEqual(rows[1]["extra_metric"], "2.5")
        self.assertEqual(json.loads(summary.read_text(encoding="utf-8")), metrics)
        before = {p: p.read_bytes() for p in self.path.iterdir()}
        with self.assertRaises(ValueError):
            save_results(self.path, [], {"invalid": float("nan")})
        self.assertEqual({p: p.read_bytes() for p in self.path.iterdir()}, before)

    def test_empty_session_still_has_timeline_header(self):
        self.record().close("interrupted")
        save_results(self.path, build_timeline([], [], [], [], []), {})
        with (self.path / "timeline.csv").open(encoding="utf-8-sig", newline="") as file:
            header, = csv.reader(file)
        self.assertTrue({"source", "input_event", "concentration_score", "transition_ms"} <= set(header))


class TimelineTests(unittest.TestCase):
    def test_short_press_and_two_samples_at_same_time(self):
        physics = [sample(0, object_x=100, left_x=0, left_y=0), sample(20, object_x=200)]
        controls = [
            sample(3, hand="left", input_event="press", x=-1, y=0, input_applied_time_ms=20),
            sample(4, hand="left", input_event="change", x=-0.5, y=0),
            sample(4, hand="right", input_event="press", x=0, y=1),
            sample(6, hand="left", input_event="release", x=0, y=0),
        ]
        gaze = [sample(7, gaze_x=None), sample(4, gaze_x=11), sample(4, gaze_x=12)]
        events = [sample(5, event="pause")]
        scores = [sample(0, concentration_score=0.0), sample(4, concentration_score=0.8)]
        rows = build_timeline(physics, controls, gaze, events, scores)
        self.assertEqual(len(rows), 12)
        self.assertEqual([r["time_ms"] for r in rows], [0, 0, 3, 4, 4, 4, 4, 4, 5, 6, 7, 20])
        eyes = [r for r in rows if r["source"] == "gaze"]
        self.assertEqual([r["gaze_x"] for r in eyes], [11, 12, None])
        self.assertEqual(rows[0]["concentration_score"], 0)
        self.assertTrue(all(r["concentration_score"] == 0.8 for r in rows[3:]))
        for row in eyes:
            self.assertEqual(row["object_x"], 100)
            self.assertEqual(row["left_activation_time_ms"], 3)
            self.assertEqual(row["right_activation_time_ms"], 4)
            self.assertTrue(row["right_active"])
            self.assertIsNone(row.get("input_event"))
        self.assertEqual(eyes[0]["left_x"], -0.5)
        self.assertTrue(eyes[0]["left_active"])
        self.assertFalse(eyes[-1]["left_active"])
        self.assertEqual(eyes[-1]["left_x"], 0)
        for row in rows:
            if row["source"] != "gaze":
                self.assertIsNone(row.get("gaze_x"))
        self.assertNotIn("source", gaze[0])
        self.assertEqual([row["input_event"] for row in rows if row["source"] == "controls"],
                         ["press", "change", "press", "release"])

    def test_same_tick_press_release_and_delayed_physics(self):
        controls = [
            sample(0, hand="right", x=1, y=0, input_event="press"),
            sample(0, hand="right", x=0, y=0, input_event="release"),
        ]
        physics = [sample(1, object_x=7, right_x=1, right_y=0, left_x=0, left_y=-1)]
        press, release, frame, eye = build_timeline(physics, controls, [sample(2, gaze_x=2)], [], [])
        self.assertTrue(press["right_active"])
        self.assertFalse(release["right_active"])
        self.assertEqual(frame["right_x"], 1)
        self.assertEqual(eye["right_x"], 0)
        self.assertEqual(eye["right_activation_time_ms"], 0)
        self.assertEqual(eye["left_activation_time_ms"], 1)
        self.assertTrue(eye["left_active"])

    def test_block_boundary_resets_state_at_identical_timestamp(self):
        physics = [sample(10, object_x=100, right_x=1, right_y=0)]
        gaze = [sample(10, block=2, gaze_x=12), sample(10, gaze_x=3)]
        scores = [sample(10, concentration_score=0.6)]
        rows = build_timeline(physics, [], gaze, [], scores)
        self.assertEqual([row["block_id"] for row in rows], [1, 1, 1, 2])
        self.assertEqual(rows[1]["object_x"], 100)
        self.assertTrue(rows[1]["right_active"])
        self.assertIsNone(rows[-1].get("object_x"))
        self.assertIsNone(rows[-1]["concentration_score"])
        self.assertIsNone(rows[-1]["right_activation_time_ms"])
        self.assertFalse(rows[-1]["right_active"])
        self.assertFalse(rows[-1]["feedback_enabled"])


if __name__ == "__main__":
    unittest.main()
