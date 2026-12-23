"""Проверки на временных метках; никаких камеры и модели трекера."""

from copy import deepcopy
import json
import unittest

from object_concentration.research_attention import analyze_attention


def _point(t, x=50, block=1, segment=0, **kwargs):
    return dict(time_ms=t, block_id=block, segment=segment, gaze_valid=True,
                gaze_x=x, gaze_y=10, **kwargs)


def _trial(gaze):
    return dict(name="carriage", meta=dict(width=100, height=50, analysis=dict(
        window_ms=200, step_ms=100, threshold=70, sustain_ms=100)),
        gaze=gaze, events=[], stimulus=[], physics=[], controls=[])


class AttentionTests(unittest.TestCase):
    def test_time_weighted_independent_of_motor_and_fixation(self):
        trial = _trial([_point(0, 0), _point(50, 100), _point(150, 99), _point(200)])
        original = deepcopy(trial)
        result = analyze_attention(trial)
        self.assertEqual(trial, original)
        self.assertEqual(result["metrics"]["inside_ms"], 100)
        self.assertEqual(result["metrics"]["outside_ms"], 100)
        self.assertEqual(result["metrics"]["visual_pct"], 50)
        self.assertEqual(result["series"][0]["visual_pct"], 50)
        trial["physics"] = [dict(object_inside=False, distance_to_target=700)]
        trial["controls"] = [dict(x=-1, y=0)]
        for i, row in enumerate(trial["gaze"]):
            row.update(fixation_id=i, gaze_speed_px_s=5000, on_target=False, on_object=False)
        self.assertEqual(analyze_attention(trial), result)

    def test_windows_onset_peak_decline_and_return(self):
        gaze = [_point(t, 50 if t < 500 or t >= 900 else -1) for t in range(0, 1201, 100)]
        result = analyze_attention(_trial(gaze))
        m = result["metrics"]
        self.assertEqual((m["onset_ms"], m["peak_ms"], m["peak_pct"]), (200, 200, 100))
        self.assertEqual((m["decline_ms"], m["periods"]), (600, 2))
        self.assertEqual((m["distractions"], m["mean_return_ms"]), (1, 400))
        self.assertEqual([e["end_ms"] for e in result["periods"]], [500, 1200])
        self.assertEqual([p["time_ms"] for p in result["series"]], list(range(200, 1201, 100)))

    def test_gaps_blanks_and_boundaries_never_join(self):
        rows = [_point(0), _point(100), _point(150, blink=True), _point(200), _point(300),
                _point(320, segment=1), _point(420, segment=1),
                _point(420, block=2), _point(520, block=2),
                _point(900, block=2), _point(1000, block=2)]
        result = analyze_attention(_trial(rows))
        self.assertEqual(result["metrics"]["usable_ms"], 500)
        self.assertEqual(result["metrics"]["visual_pct"], 100)
        self.assertIsNone(result["metrics"]["onset_ms"])
        self.assertEqual(result["series"], [])

    def test_observed_exit_but_no_observed_return(self):
        rows = [_point(0), _point(100, -1), _point(200, -1), _point(300, -1),
                _point(400, float("nan")), _point(500), _point(600), _point(700)]
        result = analyze_attention(_trial(rows))
        self.assertEqual(result["metrics"]["distractions"], 1)
        self.assertIsNone(result["metrics"]["mean_return_ms"])
        self.assertEqual([p["visual_pct"] for p in result["series"]], [50, 0, None, 100])
        self.assertIsNone(result["metrics"]["onset_ms"])
        json.dumps(result, allow_nan=False)

    def test_missing_gaze_not_zero_and_no_rating_imputation(self):
        for rows in ([], [_point(0)], [_point(0), _point(100, None)],
                     [_point(0), _point(200)], [_point(0), _point(100, blink=True)]):
            result = analyze_attention(_trial(rows))
            self.assertTrue(all(v is None for v in result["metrics"].values()))
            self.assertEqual(result["series"], [])
        trial = _trial([_point(0, -1), _point(100, -1), _point(200, -1)])
        self.assertEqual(analyze_attention(trial)["metrics"]["visual_pct"], 0)
        trial["meta"]["tracker"] = "none"
        self.assertIsNone(analyze_attention(trial)["metrics"]["visual_pct"])

    def test_count_by_unique_presentation_and_rating_without_gaze(self):
        trial = _trial([])
        trial["name"] = "attention"
        trial["stimulus"] = [
            dict(block_id=block, kind="shape", shape=shape, index=index)
            for block in (1, 2, 3)
            for index, shape in enumerate(("circle", "circle", "square"))
            for _ in range(4)]
        trial["events"] = [
            dict(block_id=1, event="response", detail="1"),
            dict(block_id=1, event="rating", detail="0"),
            dict(block_id=2, event="response", detail="4"),
            dict(block_id=2, event="rating", detail="8"),
            dict(block_id=3, event="rating", detail="11"),
            dict(block_id=3, event="response", detail="нет")]
        result = analyze_attention(trial)
        self.assertEqual(result["metrics"]["count_error"], 1.5)
        self.assertEqual(result["metrics"]["rating"], 4)
        self.assertIsNone(result["metrics"]["visual_pct"])
        self.assertEqual([r["count_error"] for r in result["answers"]], [1, 2, None])

    def test_invalid_analysis_parameters(self):
        for key, value in (("window_ms", 0), ("step_ms", -10), ("threshold", float("nan"))):
            trial = _trial([])
            trial["meta"]["analysis"][key] = value
            with self.assertRaises(ValueError):
                analyze_attention(trial)


if __name__ == "__main__":
    unittest.main()
