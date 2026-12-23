"""Проверка протокола целиком без подключённой камеры и без окна на рабочем столе."""

import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from object_concentration import exercise_live as live
from object_concentration.exercise import Block, add_commands, make_report, metadata_for, run_exercise
from object_concentration.exercise_storage import Recorder, load_display, load_session


class ExerciseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parser = argparse.ArgumentParser()
        add_commands(self.parser.add_subparsers())

    def args(self, *options):
        return self.parser.parse_args(["exercise", "--output", str(self.root), "--seed", "42", *options])

    def test_demo_roundtrip(self):
        path = run_exercise(self.args("--demo", "--block-seconds", "6", "--order", "BAAB"))
        metrics = make_report(path, video_fps=None)
        self.assertTrue(metrics["comparison"]["comparable"])
        self.assertEqual(metrics["duration_ms"], 24000)
        self.assertEqual(metrics["gaze_samples"], 720)
        self.assertIsNotNone(metrics["onset_ms"])
        self.assertTrue((path / "report.html").is_file())
        before = (path / "metrics.json").read_bytes()
        make_report(path, video_fps=None)
        self.assertEqual(before, (path / "metrics.json").read_bytes())
        self.assertFalse((path / "exercise.mp4").exists())
        self.assertNotIn('id="replay"', (path / "report.html").read_text(encoding="utf-8"))

    def test_report_racing_recording_and_recovery(self):
        meta = metadata_for(self.args(), 1000, 500)
        path = self.root / "partial"
        recorder = Recorder(path, meta)
        try:
            Block(meta, 1, recorder).step()
            with self.assertRaisesRegex(RuntimeError, "занята"):
                make_report(path)
            self.assertFalse((path / "metrics.json").exists())
        finally:
            recorder.close("recording")  # Состояние на диске после обрыва процесса.
        self.assertFalse(make_report(path)["comparison"]["comparable"])

    def test_short_press_and_delayed_frames(self):
        meta = metadata_for(self.args(), 1000, 500)
        path = self.root / "recording"
        recorder = Recorder(path, meta)
        try:
            b = Block(meta, 1, recorder)
            b.change("left", 1, 0, 1)
            b.change("left", 0, 0, 3)
            b.step()
            eyes = Mock()
            eyes.drain.return_value = [
                dict(capture_ns=t, processed_ns=35_000_000, gaze_valid=False)
                for t in (1_000_000, 5_000_000, 20_000_000, 32_000_000)
            ]
            ui = live.Live(None, None, eyes)
            ui.segments = [live.Segment(b, 3_000_000, 0, 11_333_333), live.Segment(b, 30_000_000, 1)]
            ui.drain()
            b.step()
        finally:
            recorder.close("aborted")
        _, _, commands, gaze, _ = load_session(path)
        self.assertEqual(len(commands), 2)
        self.assertIsNone(commands[0]["input_applied_time_ms"])
        self.assertAlmostEqual(commands[1]["input_applied_time_ms"], 1000 / 120)
        self.assertEqual([row["segment"] for row in gaze], [1, 2])
        self.assertEqual(gaze[0]["time_ms"], 2)
        self.assertAlmostEqual(gaze[1]["time_ms"], 2 + 1000 / 120)

    def play(self, abort):
        pg = live.pg
        now = 0

        def tick(hz):
            nonlocal now
            now += round(1e9 / hz)

        def key(k):
            return pg.event.Event(pg.KEYDOWN, key=k)

        def events():
            if now > 20_000_000_000:
                self.fail("Тест застрял на экране ожидания")
            if now == 0:
                return [key(pg.K_RETURN)]
            if 3_000_000_000 <= now < 3_004_000_000:
                return [key(pg.K_d), key(pg.K_UP)]
            if 3_100_000_000 <= now < 3_104_000_000:
                return [key(pg.K_SPACE)]
            if 3_104_000_000 <= now < 3_109_000_000:
                return [key(pg.K_ESCAPE if abort else pg.K_RETURN)]
            return []

        with patch.dict(os.environ, SDL_VIDEODRIVER="dummy"), patch.object(live, "_enable_dpi"), \
                patch.object(live, "perf_counter_ns", side_effect=lambda: now), \
                patch.object(pg.time, "Clock", return_value=Mock(tick=tick)), \
                patch.object(pg.event, "get", side_effect=events):
            return run_exercise(self.args("--windowed", "--no-gaze", "--practice-seconds", "0",
                                          "--block-seconds", "1"))

    def test_keyboard_no_camera(self):
        path = self.play(False)
        meta, physics, commands, gaze, events = load_session(path)
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(len(physics), 4 * 121)
        self.assertEqual({r["hand"] for r in commands}, {"left", "right"})
        self.assertFalse(gaze)
        self.assertIn("resume", [e["event"] for e in events])
        display = load_display(path)
        self.assertEqual({r["block_id"] for r in display}, {1, 2, 3, 4})
        self.assertLess(len(display), len(physics))
        self.assertGreater(len({r["object_x"] for r in display}), 1)
        metrics = make_report(path)
        self.assertIsNone(metrics["mean_score"])
        self.assertTrue(metrics["comparison"]["comparable"])
        import av
        with av.open(str(path / "exercise.mp4")) as video:
            self.assertEqual(video.duration, 4_000_000)
            self.assertEqual(video.streams.video[0].frames, 120)

    def test_escape_during_pause(self):
        path = self.play(True)
        self.assertEqual(load_session(path)[0]["status"], "aborted")
        self.assertFalse(make_report(path)["comparison"]["comparable"])
        self.assertTrue((path / "replay.mp4").is_file())
