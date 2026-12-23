import argparse
import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av

from object_concentration.exercise import add_commands, demo, make_report, metadata_for
from object_concentration.exercise_storage import Recorder
from object_concentration.exercise_video import frames


class VideoTest(unittest.TestCase):
    def test_frame_selection_does_not_predict_or_bridge_gaps(self):
        def sample(t, source, block=1, **data):
            return dict(time_ms=t, source=source, block_id=block, **data)

        start = sample(0, "physics", object_x=0)
        end = sample(500, "physics", 2, object_x=2)
        display = [sample(0, "display", object_x=10), sample(75, "display", object_x=20)]
        gaze = dict(gaze_valid=True, filtered_x=25, filtered_y=50)
        timeline = [
            start, sample(10, "gaze", **gaze),
            sample(20, "controls", hand="left", x=1, y=0),
            sample(25, "controls", hand="right", x=-1, y=0),
            sample(50, "physics", object_x=1), sample(105, "gaze", gaze_valid=False),
            sample(150, "gaze", **gaze), sample(200, "events", event="pause"),
            sample(200, "events", event="resume"), sample(220, "gaze", **gaze),
            sample(380, "gaze", **gaze), sample(400, "physics", 2, object_x=2), end,
        ]
        result = list(frames([start, end], display, timeline, 30, 100))
        self.assertEqual(len(result), 15)
        self.assertIsNone(result[0][2])
        self.assertEqual(result[1][2:], ((25, 50), (1, 0), (-1, 0)))
        self.assertEqual(result[2][1]["object_x"], 10)  # Следующий кадр ещё не показан.
        self.assertEqual(result[3][1]["object_x"], 20)
        self.assertIsNone(result[4][2])  # Потеря взгляда.
        self.assertEqual(result[6][2:], (None, (0, 0), (0, 0)))  # Пауза.
        self.assertIsNone(result[10][2])  # Устаревшая точка.
        self.assertIsNone(result[12][2])  # Новый блок.
        self.assertEqual(result[12][1]["block_id"], 2)

    def test_two_decodable_files_and_embedded_replay(self):
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers())
        args = parser.parse_args(["exercise", "--demo", "--seed", "11", "--block-seconds", "1",
                                  "--interval", "0.1", "--duration", "0.5", "--video-fps", "15"])
        meta = metadata_for(args, 481, 271)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "сессия"
            recorder = Recorder(path, meta)
            try:
                demo(meta, recorder)
            finally:
                recorder.close("completed")
            make_report(path, video_fps=args.video_fps)
            heights = []
            for name in ("exercise.mp4", "replay.mp4"):
                with av.open(str(path / name)) as video:
                    stream = video.streams.video[0]
                    self.assertEqual(stream.codec_context.name, "h264")
                    self.assertEqual(stream.codec_context.width % 2, 0)
                    heights.append(stream.codec_context.height)
                    times = [frame.time for frame in video.decode(video=0)]
                    self.assertEqual(times, [i / 15 for i in range(60)])
            self.assertGreater(heights[1], heights[0])
            html = (path / "report.html").read_bytes()
            embedded = html.split(b"data:video/mp4;base64,", 1)[1].split(b'"', 1)[0]
            replay = (path / "replay.mp4").read_bytes()
            self.assertEqual(base64.b64decode(embedded, validate=True), replay)
            with patch("object_concentration.exercise_video.av.open", side_effect=OSError("codec")):
                with self.assertRaisesRegex(RuntimeError, "без видео"):
                    make_report(path)
            self.assertEqual((path / "replay.mp4").read_bytes(), replay)
            self.assertNotIn(b"data:video/mp4", (path / "report.html").read_bytes())
