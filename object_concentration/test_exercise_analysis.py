"""Проверки анализа по журналам, без камеры, Pygame и ML-моделей."""

import json
import math
import unittest
from copy import deepcopy

from object_concentration.exercise_analysis import analyze
from object_concentration.exercise_input import hand_metrics
from object_concentration.exercise_storage import build_timeline


def _frame(t, distance=0, block=1, feedback=True, **updates):
    row = dict(time_ms=t, block_id=block, feedback_enabled=feedback,
               target_x=10, target_y=20, object_x=10 - distance, object_y=20,
               distance_to_target=distance, object_inside=distance <= 2,
               disturbance_id=0, disturbance_x=0, disturbance_y=0,
               left_x=0, left_y=0, right_x=0, right_y=0)
    row.update(updates)
    return row


def _gaze(t, block=1, feedback=True, **updates):
    row = dict(time_ms=t, block_id=block, feedback_enabled=feedback, segment=0,
               gaze_valid=True, on_object=True, on_target=False)
    row.update(updates)
    return row


def _session(order):
    meta = dict(order=order, block_seconds=5, status="completed")
    physics, controls, gaze = [], [], []
    for block, condition in enumerate(order, 1):
        a = condition == "A"
        start = (block - 1) * 5000
        delay = 100 if a else 200
        for t in range(0, 5001, 100):
            impulse = 500 <= t < 1000
            physics.append(_frame(start + t, 1 if a else 5, block, a,
                                  disturbance_id=int(impulse),
                                  disturbance_x=-(1 + (block - 1) // 2) if impulse else 0,
                                  left_x=int(500 + delay <= t < 1000)))
            gaze.append(_gaze(start + t, block, a, on_object=a))
        for t, x in ((500 + delay, 1), (1000, 0)):
            controls.append(dict(time_ms=start + t, block_id=block, feedback_enabled=a,
                                 hand="left", x=x, y=0))
    return meta, physics, controls, gaze, []


class MotionTests(unittest.TestCase):
    def test_irregular_intervals_and_unfinished_exit(self):
        # Последняя точка влияет на максимум и выход, но не на среднее.
        rows = [_frame(0), _frame(100, 4), _frame(400, 2), _frame(600, 9)]
        metrics, scores = analyze({}, rows[::-1], [], [], [])
        self.assertEqual(metrics["duration_ms"], 600)
        self.assertEqual(metrics["inside_pct"], 50)
        self.assertAlmostEqual(metrics["mean_distance"], 1600 / 600)
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(5600 / 600))
        self.assertEqual(metrics["max_distance"], 9)
        self.assertEqual(metrics["exits"], 2)
        self.assertEqual(metrics["returns_ms"], [300])
        self.assertEqual(metrics["mean_return_ms"], 300)
        self.assertEqual(metrics["max_hold_ms"], 200)
        self.assertEqual(scores, [])

    def test_pause_at_fractional_frame_resets_hold_and_reaction(self):
        rows = [_frame(0), _frame(100, 1, disturbance_id=1, disturbance_x=-1),
                _frame(120, 1, disturbance_id=1, disturbance_x=-1), _frame(400)]
        events = [dict(block_id=1, time_ms=150, event=e) for e in ("pause", "resume")]
        controls = [dict(time_ms=200, block_id=1, hand="left", x=1, y=0)]
        metrics, _ = analyze({}, rows, controls, [], events)
        self.assertEqual(metrics["duration_ms"], 400)
        self.assertEqual(metrics["max_hold_ms"], 250)
        self.assertEqual(metrics["hands"]["left"]["active_ms"], 200)
        self.assertIsNone(metrics["hands"]["left"]["reaction_ms"])

    def test_empty_or_single_snapshot(self):
        for rows in ([], [_frame(0)]):
            metrics, scores = analyze({}, rows, [], [], [])
            self.assertEqual(metrics["duration_ms"], 0)
            for name in ("inside_pct", "rmse", "mean_distance", "valid_pct", "mean_score"):
                self.assertIsNone(metrics[name])
            self.assertFalse(metrics["comparison"]["comparable"])
            self.assertEqual(scores, [])
            json.dumps(metrics, allow_nan=False)


class EyeTests(unittest.TestCase):
    def test_intersecting_regions_fixations_and_missing_frames(self):
        eyes = [_gaze(0, fixation_id=1, fixation_duration_ms=0),
                _gaze(50, on_target=True, fixation_id=1, fixation_duration_ms=50,
                      gaze_speed_px_s=12),
                _gaze(100, on_object=False, on_target=True, transition_ms=40,
                      gaze_speed_px_s=18, gaze_speed_deg_s=2.5, fast_shift=True),
                _gaze(150, gaze_valid=False, on_object=None, on_target=None),
                _gaze(300, on_object=False)]
        m, _ = analyze({}, [_frame(0), _frame(300)], [], eyes, [])
        self.assertEqual(m["valid_pct"], 80)
        self.assertEqual(m["invalid_samples"], 1)
        self.assertEqual((m["on_object_pct"], m["on_target_pct"], m["outside_pct"]), (50, 50, 25))
        self.assertEqual((m["fixations"], m["mean_fixation_ms"]), (1, 50))
        self.assertEqual((m["switches"], m["mean_transition_ms"]), (1, 40))
        self.assertEqual((m["mean_gaze_speed_px_s"], m["max_gaze_speed_px_s"]), (15, 18))
        self.assertEqual((m["mean_gaze_speed_deg_s"], m["fast_shifts"]), (2.5, 1))
        self.assertAlmostEqual(m["gaze_hz"], 4 / 0.3)
        self.assertEqual((m["gaze_gaps"], m["missing_samples"]), (1, 2))

    def test_disabled_sparse_invalid_and_long_gap(self):
        frames = [_frame(0), _frame(3000)]
        eyes = [_gaze(t) for t in range(0, 3001, 100)]
        for metadata, gaze in (({"tracker": "none"}, eyes), ({}, []), ({}, eyes[:2]),
                               ({}, eyes[:10] + eyes[12:]),
                               ({}, [dict(r, gaze_valid=False) for r in eyes]),
                               ({}, [dict(r, gaze_valid=i % 2 == 0) for i, r in enumerate(eyes)])):
            metrics, scores = analyze(metadata, frames, [], gaze, [])
            self.assertEqual(scores, [])
            for key in ("mean_score", "max_score", "peak_ms", "onset_ms"):
                self.assertIsNone(metrics[key])
            self.assertEqual(metrics["periods"], [])


class ScoreTests(unittest.TestCase):
    def test_exact_sustained_duration_and_peak(self):
        eyes = [_gaze(t, on_target=True) for t in range(0, 5001, 100)]
        metrics, scores = analyze({}, [_frame(0), _frame(5000)], [], eyes, [])
        self.assertEqual([r["time_ms"] for r in scores], list(range(3000, 5001, 100)))
        self.assertEqual(scores[0], dict(time_ms=3000, block_id=1, feedback_enabled=True,
                                         concentration_score=100))
        self.assertEqual(metrics["mean_score"], 100)
        self.assertEqual(metrics["peak_ms"], 3000)
        self.assertEqual(metrics["onset_ms"], 3000)
        self.assertEqual(metrics["periods"], [[3000, 5000]])
        self.assertEqual(metrics["period_durations_ms"], [2000])
        self.assertEqual(metrics["drops"], 0)

    def test_controls_direction_cancellation_and_threshold_equality(self):
        eyes = [_gaze(t) for t in range(0, 5001, 100)]
        for left, right, expected in ((1, 0, 70), (0, 0, 50), (1, -1, 50), (-1, 0, 50)):
            rows = [_frame(t, 5, left_x=left, right_x=right) for t in (0, 5000)]
            metrics, scores = analyze({}, rows, [], eyes, [])
            self.assertTrue(all(r["concentration_score"] == expected for r in scores))
            self.assertEqual(metrics["onset_ms"], 3000 if expected == 70 else None)

    def test_time_integral_with_partial_intervals_and_drop(self):
        cfg = dict(window_ms=300, step_ms=100, sustain_ms=200, weights=[0, 1, 0])
        frames = [_frame(0), _frame(450, 5), _frame(800)]
        eyes = [_gaze(t) for t in range(0, 801, 100)]
        m, scores = analyze({"analysis": cfg}, frames, [], eyes, [])
        self.assertEqual([round(s["concentration_score"]) for s in scores], [100, 100, 83, 50, 17, 0])
        self.assertEqual(m["periods"], [[300, 600]])
        self.assertEqual(m["concentrated_ms"], 300)
        self.assertEqual(m["drop_times_ms"], [600])

    def test_segment_pause_or_missing_camera_data_breaks_period(self):
        eyes = [_gaze(t) for t in range(0, 9001, 100)]
        event = dict(time_ms=4500, block_id=1, event="pause")
        for gaze, events in ((eyes, [event]), (eyes[:45] + [dict(r, segment=1) for r in eyes[45:]], []),
                             (eyes[:44] + eyes[47:], [])):
            m, scores = analyze({}, [_frame(0), _frame(9000)], [], gaze, events)
            self.assertTrue(scores)
            self.assertFalse(any(4600 <= s["time_ms"] <= 7300 for s in scores
                                 if s["concentration_score"] is not None))
            self.assertFalse(m["periods"])
            self.assertFalse(m["drops"])

    def test_timeline_resets_on_pause_and_loss_of_camera(self):
        # Разные взгляды с одной меткой на границе паузы нельзя усреднить.
        before = [_gaze(t) for t in range(0, 4001, 100)]
        after = [_gaze(t, segment=1, on_object=False) for t in range(4000, 7101, 100)]
        markers = [dict(time_ms=4000, block_id=1, event="pause")]
        frames = [_frame(t) for t in (0, 4200, 7600, 8000)]
        m, scores = analyze({}, frames, [], before + after, markers)
        # Последний кадр в 7100 покрывает окна до 7300 включительно (предел 250 мс).
        self.assertEqual(m["mean_score"], (11 * 100 + 4 * 50) / 15)
        self.assertEqual([r["time_ms"] for r in scores if r["concentration_score"] is None],
                         [4000, 7400])
        timeline = build_timeline(frames, [], before + after, markers, scores)
        for row in timeline:
            if row["time_ms"] in (4200, 7600):
                self.assertIsNone(row["concentration_score"])
        self.assertEqual(m["drops"], 0)

    def test_invalid_configuration(self):
        for cfg in (dict(weights=None), dict(weights=[]), dict(weights=[1]), dict(weights=[1, 2, 3, 4]),
                    dict(weights=[0, 0, 0]), dict(weights=[-1, 1, 1]), dict(step_ms=0),
                    dict(window_ms=-1), dict(threshold=101), dict(sustain_ms=-1),
                    dict(step_ms=math.nan), dict(window_ms=math.inf)):
            with self.assertRaises(ValueError):
                analyze({"analysis": cfg}, [], [], [], [])


class ComparisonTests(unittest.TestCase):
    def test_both_orders_same_direction_no_shared_boundaries(self):
        for order, pairs in (("ABBA", [(1, 2), (4, 3)]), ("BAAB", [(2, 1), (3, 4)])):
            session = _session(order)
            original = deepcopy(session)
            m, scores = analyze(*session)
            self.assertEqual(original, session)
            self.assertEqual(m["hands"], hand_metrics(session[1], session[2]))
            self.assertEqual(len(scores), 4 * 21)
            self.assertEqual(m["max_hold_ms"], 5000)
            self.assertEqual(m["exits"], 0)
            self.assertEqual(m["duration_ms"], 20000)
            cmp = m["comparison"]
            self.assertTrue(cmp["comparable"])
            self.assertEqual([(p["A"], p["B"]) for p in cmp["pairs"]], pairs)
            self.assertEqual(cmp["A"]["concentrated_ms"], 4000)
            self.assertEqual(cmp["B"]["concentrated_ms"], 0)
            self.assertIn("с подсветкой", cmp["summary"])
            for group in [cmp, *cmp["pairs"]]:
                delta = group["differences"]
                self.assertEqual(delta["inside_pct"], 100)
                self.assertEqual(delta["rmse"], -4)
                self.assertEqual(delta["left.active_ms"], 200 if group is cmp else 100)
                self.assertEqual(delta["left.reaction_ms"], -100)
                self.assertIsNone(delta["right.reaction_ms"])
                self.assertEqual(delta["on_object_pct"], 100)
                self.assertGreater(delta["mean_score"], 0)
            json.dumps((m, scores), allow_nan=False)

    def test_incomplete_or_unmatched_disables_inference(self):
        for case in ("missing", "short", "status", "order", "impulse", "time"):
            meta, frames, controls, eyes, events = _session("ABBA")
            if case == "missing":
                frames = frames[:51]
            elif case == "short":
                frames.pop()
            elif case == "status":
                meta["status"] = "aborted"
            elif case == "order":
                meta["order"] = "BAAB"
            elif case == "impulse":
                frames[5]["disturbance_x"] = -7
            else:
                frames[5]["time_ms"] += 50
            m, _ = analyze(meta, frames, controls, eyes, events)
            cmp = m["comparison"]
            self.assertFalse(cmp["comparable"], case)
            self.assertEqual(cmp["differences"], {})
            self.assertIn("Недостаточно данных", cmp["summary"])

    def test_motor_comparison_without_gaze(self):
        meta, frames, controls, _, events = _session("ABBA")
        m, scores = analyze(meta, frames, controls, [], events)
        self.assertEqual(scores, [])
        delta = m["comparison"]["differences"]
        self.assertEqual(delta["rmse"], -4)
        for key in ("on_object_pct", "fixations", "mean_score", "concentrated_ms", "drops"):
            self.assertIsNone(delta[key])

    def test_missing_gaze_in_one_block_does_not_compare_unpaired_scores(self):
        meta, frames, controls, eyes, events = _session("ABBA")
        m, _ = analyze(meta, frames, controls, [r for r in eyes if r["block_id"] != 1], events)
        cmp = m["comparison"]
        self.assertIsNone(cmp["differences"]["mean_score"])
        self.assertIsNone(cmp["differences"]["on_object_pct"])
        self.assertGreater(cmp["pairs"][1]["differences"]["mean_score"], 0)


if __name__ == "__main__":
    unittest.main()
