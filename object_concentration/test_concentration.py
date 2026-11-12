import tempfile
import unittest
from pathlib import Path

import numpy as np

from object_concentration.avi import read_avi, write_avi
from object_concentration.detect import detect_frame, measure_frames
from object_concentration.gaze import gaze_for_points, read_gaze, score_gaze, write_gaze
from object_concentration.generate import SAMPLE_OFFSETS, Scene, render_frame, render_trajectory
from object_concentration.metric import summarize
from object_concentration.video import read_video


class MetricTests(unittest.TestCase):
    def test_boundary_and_missing_frame(self) -> None:
        result = summarize(
            [14.0, -14.0, 14.0000001, None],
            line_spacing_px=28.0,
            target_y=258.0,
            target_index=2,
            line_count=5,
        )
        self.assertEqual(result.on_line, 2)
        self.assertEqual(result.missed, 1)
        self.assertAlmostEqual(result.degree, 0.5)
        self.assertIsNotNone(result.rmse_px)
        self.assertAlmostEqual(result.rmse_px, 14.0, places=5)
        self.assertAlmostEqual(result.degree_soft, 0.5, places=5)

    def test_perfect_hold(self) -> None:
        result = summarize([0.0], 28.0, 258.0, 2, 5)
        self.assertEqual(result.degree, 1.0)
        self.assertEqual(result.rmse_px, 0.0)
        self.assertEqual(result.degree_soft, 1.0)

    def test_empty_and_bad_spacing(self) -> None:
        with self.assertRaises(ValueError):
            summarize([], 28.0, 0.0, 0, 2)
        with self.assertRaises(ValueError):
            summarize([0.0], 0.0, 0.0, 0, 2)
        missed = summarize([None], 28.0, 0.0, 0, 2)
        self.assertEqual(missed.degree, 0.0)
        self.assertIsNone(missed.rmse_px)
        self.assertIsNone(missed.degree_soft)


class DetectionTests(unittest.TestCase):
    def test_centers_match_trajectory_including_line_overlap(self) -> None:
        scene = Scene(
            width=320,
            height=180,
            field=(8, 24, 312, 170),
            line_ys=(50, 70, 90, 110, 130),
            bar_w=41,
            bar_h=11,
        )
        offsets = (0, 6, scene.spacing // 2, scene.spacing // 2 + 1, -12, -15)
        frames, points = render_trajectory(scene, offsets)
        hits = [detect_frame(frame) for frame in frames]
        for hit, (x, y, offset) in zip(hits, points):
            self.assertIsNotNone(hit.object_y)
            self.assertEqual(len(hit.line_ys), 5)
            self.assertAlmostEqual(hit.object_x, x, places=6)
            self.assertAlmostEqual(hit.object_y, y, places=6)
            truth_on = abs(offset) <= scene.spacing / 2
            found_on = abs(hit.object_y - scene.target_y) <= scene.spacing / 2
            self.assertEqual(found_on, truth_on)

    def test_blank_field_has_no_object(self) -> None:
        scene = Scene()
        frame = render_frame(scene, 480, scene.target_y)
        empty = frame.copy()
        half_h = scene.bar_h // 2
        half_w = scene.bar_w // 2
        empty[
            scene.target_y - half_h : scene.target_y + half_h + 1,
            480 - half_w : 480 + half_w + 1,
        ] = empty[scene.target_y - half_h - 30, 480]
        hit = detect_frame(empty)
        self.assertIsNone(hit.object_y)
        self.assertGreaterEqual(len(hit.line_ys), 2)

    def test_sample_offsets_score(self) -> None:
        scene = Scene()
        frames, _points = render_trajectory(scene, SAMPLE_OFFSETS)
        result = measure_frames(frames)
        half = scene.spacing / 2
        expected_on = sum(abs(offset) <= half for offset in SAMPLE_OFFSETS)
        self.assertEqual(result.on_line, expected_on)
        self.assertEqual(result.missed, 0)
        self.assertEqual(result.frames, len(SAMPLE_OFFSETS))
        self.assertAlmostEqual(result.degree, expected_on / len(SAMPLE_OFFSETS))
        self.assertAlmostEqual(result.line_spacing_px, scene.spacing, places=6)
        self.assertAlmostEqual(result.target_y, scene.target_y, places=6)


class GazeTests(unittest.TestCase):
    def test_every_seventh_frame_looks_away_from_the_bar(self) -> None:
        scene = Scene()
        frames, points = render_trajectory(scene, SAMPLE_OFFSETS)
        gazes = gaze_for_points(scene.field, points)
        hits = [detect_frame(frame) for frame in frames]
        result = score_gaze(hits, gazes, scene.target_y, scene.spacing)
        away = sum(index % 7 == 0 for index in range(len(points)))
        self.assertEqual(result.on_object, len(points) - away)
        self.assertEqual(result.joint, 17)
        self.assertAlmostEqual(result.degree_joint, 17 / len(points))
        self.assertEqual(result.frames, len(points))
        self.assertLess(result.degree_line, result.degree_object)
        self.assertIsNotNone(result.rmse_to_object_px)

    def test_gaze_file_roundtrip_and_length_mismatch(self) -> None:
        gazes = [(1, 2), (3, 4)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.gaze.csv"
            write_gaze(path, gazes)
            self.assertEqual(read_gaze(path), gazes)
        hits = [detect_frame(render_frame(Scene(), 480, Scene().target_y))]
        with self.assertRaises(ValueError):
            score_gaze(hits, gazes, 258.0, 28.0)


class AviTests(unittest.TestCase):
    def test_odd_width_roundtrip(self) -> None:
        frame = np.arange(17 * 31 * 3, dtype=np.uint8).reshape(17, 31, 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "odd.avi"
            write_avi(path, [frame, frame[::-1]], fps=5)
            restored = read_avi(path)
        self.assertEqual(len(restored), 2)
        self.assertTrue(np.array_equal(restored[0], frame))
        self.assertTrue(np.array_equal(restored[1], frame[::-1]))

    def test_empty_file_and_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder) / "empty.avi"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError):
                read_video(empty)
            with self.assertRaises(FileNotFoundError):
                read_video(Path(folder) / "no-such.avi")

    def test_measure_reads_written_video(self) -> None:
        scene = Scene(
            width=320,
            height=180,
            field=(8, 24, 312, 170),
            line_ys=(50, 70, 90, 110, 130),
            bar_w=41,
            bar_h=11,
        )
        frames, _points = render_trajectory(scene, (0, 4, -15))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.avi"
            write_avi(path, frames, fps=8)
            from object_concentration import measure_video

            result = measure_video(str(path))
        self.assertEqual(result.frames, 3)
        self.assertEqual(result.missed, 0)
        self.assertEqual(result.on_line, 2)


if __name__ == "__main__":
    unittest.main()
