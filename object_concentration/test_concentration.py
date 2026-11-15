import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import numpy as np

from object_concentration.avi import read_avi, read_avi_fps, write_avi
from object_concentration.detect import detect_frame, measure_frames
from object_concentration.gaze import gaze_for_points, read_gaze, score_gaze, write_gaze
from object_concentration.generate import SAMPLE_OFFSETS, Scene, render_frame, render_trajectory
from object_concentration.metric import summarize
from object_concentration.video import read_video, video_fps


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

    def test_fps_comes_from_avi_header(self) -> None:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.avi"
            write_avi(path, [frame], fps=8)
            self.assertEqual(read_avi_fps(path), 8.0)
            self.assertEqual(video_fps(path), 8.0)
            other = Path(folder) / "note.txt"
            other.write_text("no", encoding="utf-8")
            self.assertIsNone(read_avi_fps(other))


class GazeTrackingTests(unittest.TestCase):
    def test_yunet_face_uses_eye_points(self) -> None:
        from object_concentration.track import pupils_in_face

        gray = np.full((160, 200), 220, dtype=np.uint8)
        gray[56:64, 76:84] = 5
        gray[56:64, 116:124] = 5
        face = (50, 30, 100, 80, 80, 60, 120, 60)
        ratio_x, ratio_y = pupils_in_face(gray, face)
        self.assertAlmostEqual(ratio_x, 0.5, delta=0.08)
        self.assertAlmostEqual(ratio_y, 0.5, delta=0.08)
        self.assertIsNone(pupils_in_face(gray, (50, 30, 100, 80, 0, 0, 0, 0)))

    def test_pupil_is_the_dark_spot(self) -> None:
        from object_concentration.track import pupil_ratio

        gray = np.full((40, 60), 220, dtype=np.uint8)
        gray[16:24, 28:40] = 5
        ratio_x, ratio_y = pupil_ratio(gray)
        self.assertAlmostEqual(ratio_x, 33.5 / 60, places=2)
        self.assertAlmostEqual(ratio_y, 19.5 / 40, places=2)
        self.assertIsNone(pupil_ratio(np.full((30, 40), 128, dtype=np.uint8)))
        self.assertIsNone(pupil_ratio(np.zeros((5, 5), dtype=np.uint8)))

    def test_pick_eyes_drops_overlap_and_tiny_boxes(self) -> None:
        from object_concentration.track import pick_eyes

        eyes = [(0, 0, 20, 10), (4, 0, 30, 12), (80, 0, 28, 12), (2, 2, 5, 5)]
        picked = pick_eyes(eyes, face_w=160, face_h=80)
        self.assertEqual(picked, [(4, 0, 30, 12), (80, 0, 28, 12)])

    def test_iris_ratio_uses_image_left_to_right(self) -> None:
        from object_concentration.track import iris_ratio

        class Mark:
            def __init__(self, x: float, y: float) -> None:
                self.x = x
                self.y = y

        marks = [Mark(0.5, 0.5) for _ in range(478)]
        marks[33] = Mark(0.20, 0.40)
        marks[133] = Mark(0.40, 0.40)
        marks[159] = Mark(0.30, 0.30)
        marks[145] = Mark(0.30, 0.50)
        marks[468] = Mark(0.25, 0.35)
        marks[362] = Mark(0.80, 0.40)
        marks[263] = Mark(0.60, 0.40)
        marks[386] = Mark(0.70, 0.30)
        marks[374] = Mark(0.70, 0.50)
        marks[473] = Mark(0.65, 0.35)
        ratio_x, ratio_y = iris_ratio(marks)
        self.assertAlmostEqual(ratio_x, 0.25)
        self.assertAlmostEqual(ratio_y, 0.25)
        self.assertIsNone(iris_ratio(marks[:10]))

    def test_tobii_averages_valid_eyes(self) -> None:
        from object_concentration.track import tobii_gaze_point

        both = tobii_gaze_point(
            {
                "left_gaze_point_validity": 1,
                "left_gaze_point_on_display_area": (0.2, 0.4),
                "right_gaze_point_validity": 1,
                "right_gaze_point_on_display_area": (0.4, 0.6),
            }
        )
        self.assertAlmostEqual(both[0], 0.3)
        self.assertAlmostEqual(both[1], 0.5)
        lost = tobii_gaze_point(
            {
                "left_gaze_point_validity": 0,
                "left_gaze_point_on_display_area": (0.2, 0.4),
                "right_gaze_point_validity": 1,
                "right_gaze_point_on_display_area": (float("nan"), 0.2),
            }
        )
        self.assertIsNone(lost)

    def test_calibration_map_and_lost_frames(self) -> None:
        from object_concentration.capture import _fill_leading, resolve_point
        from object_concentration.track import fit_gaze_map, identity_map, smooth_gaze

        samples = []
        for tracker_x, tracker_y in ((0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8), (0.5, 0.5)):
            samples.append((tracker_x, tracker_y, 100 + 800 * tracker_x, 50 + 400 * tracker_y))
        gaze_map = fit_gaze_map(samples, width=1000, height=500)
        self.assertEqual(gaze_map.apply(0.5, 0.5), (500, 250))
        self.assertEqual(identity_map(100, 50).apply(2.0, -1.0), (99, 0))
        self.assertIsNone(identity_map(100, 50).apply(float("nan"), 0.2))
        with self.assertRaises(ValueError):
            fit_gaze_map([(0.5, 0.5, 0, 0), (0.5, 0.5, 10, 10), (0.5, 0.5, 20, 0)], 100, 100)
        with self.assertRaises(ValueError):
            fit_gaze_map([(0.2, 0.2, 1, 1), (0.8, 0.2, 2, 1), (float("nan"), 0.8, 3, 3)], 100, 100)
        self.assertEqual(smooth_gaze(None, (10, 20)), (10.0, 20.0))
        self.assertEqual(smooth_gaze((0.0, 0.0), (10, 10), alpha=0.5), (5.0, 5.0))

        point, smoothed, missed = resolve_point(None, identity_map(100, 80), None, 100, 80)
        self.assertEqual((point, smoothed, missed), ((50, 40), None, 1))
        point, smoothed, missed = resolve_point((0.0, 0.0), identity_map(100, 80), None, 100, 80)
        self.assertEqual(missed, 0)
        self.assertEqual(point, (0, 0))
        held, held_smooth, held_miss = resolve_point(None, identity_map(100, 80), smoothed, 100, 80)
        self.assertEqual(held_miss, 1)
        self.assertEqual(held, point)
        self.assertEqual(held_smooth, smoothed)
        self.assertEqual(
            _fill_leading([(50, 40), (50, 40), (10, 12), (11, 12)], [True, True, False, False]),
            [(10, 12), (10, 12), (10, 12), (11, 12)],
        )

    def test_capture_command_stops_before_opening_a_camera(self) -> None:
        from object_concentration.__main__ import main

        errors = StringIO()
        with redirect_stderr(errors):
            code = main(["capture", "missing.avi", "--no-calibrate"])
        self.assertEqual(code, 1)
        self.assertIn("Tobii", errors.getvalue())

        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "no-such.avi"
            errors = StringIO()
            with redirect_stderr(errors):
                code = main(["capture", str(missing), "--fullscreen"])
            self.assertEqual(code, 1)
            self.assertIn("не найдено", errors.getvalue())

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.avi"
            write_avi(path, [frame, frame], fps=5)
            errors = StringIO()
            with redirect_stderr(errors):
                code = main(["capture", str(path), "--fps", "0"])
            self.assertEqual(code, 1)
            self.assertIn("Частота", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
