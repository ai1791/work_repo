"""Проверки автономных отчётов без окна, камеры и сетевых запросов."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from object_concentration.exercise_report import write_report
from object_concentration.research_report import write_comparison, write_trial, write_visit


def _load(path, key="data"):
    def invalid(value):
        raise ValueError(value)

    html = path.read_text(encoding="utf-8")
    text = html.split(f'<script id="{key}" type="application/json">')[1].split("</script>")[0]
    return html, json.loads(text, parse_constant=invalid)


class ResearchReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "визит"
        self.meta = {"synthetic": False, "status": "completed", "input": "joystick",
                     "profile": {"diagnosis": "не для публикации"}, "group": "не для публикации"}
        self.record = {"group": "control", "participant_id": "p1", "visit_id": "v1",
                       "profile": {"comment": "не для публикации", "visual_conditions": "очки"},
                       "input": "joystick", "synthetic": False,
                       "features": {"carriage.inside_A_pct": 80, "carriage.inside_B_pct": 74}}

    def test_trial_self_contained_private_and_gapped(self):
        detail = '</script><script src="https://example.invalid/a"></script>'
        trial = dict(name="fixation_before", meta=self.meta, gaze=[
            dict(time_ms=0, segment=1, gaze_valid=True, gaze_x=0, filtered_x=0),
            dict(time_ms=15, segment=1, gaze_valid=False, gaze_x=77, filtered_x=77),
            dict(time_ms=30, segment=2, gaze_valid=True, gaze_x=2, filtered_x=1.5),
            dict(time_ms=45, segment=2, gaze_valid=True, blink=True, gaze_x=12),
        ], events=[dict(time_ms=1, event="pause", detail=detail)])
        result = dict(name=trial["name"], eyes=dict(metrics={"valid_pct": 50, "rms_px": float("inf")},
                                                   series=[dict(time_ms=0, dx_px=1, dy_px=2)]))
        before = deepcopy(trial)
        write_trial(self.path, trial, result)
        html, data = _load(self.path / "report.html")
        self.assertEqual(trial, before)
        self.assertEqual(html.count("plotly.js v"), 1)
        self.assertNotRegex(html, r"(?i)<script\s+src=")
        self.assertNotIn("не для публикации", html)
        self.assertNotIn("Демонстрация ·", html)
        self.assertNotIn(detail, html)
        self.assertEqual(data["streams"]["events"][0]["detail"], detail)
        gaze = data["streams"]["gaze"]
        self.assertEqual([p.get("filtered_x") for p in gaze], [0, None, 1.5, None])
        self.assertEqual(gaze[1], {"time_ms": 15, "segment": 1})
        self.assertNotIn("gaze_x", gaze[-1])
        self.assertIsNone(data["result"]["eyes"]["metrics"]["rms_px"])
        self.assertIn("Облако фиксации", html)
        self.assertEqual(list(self.path.iterdir()), [self.path / "report.html"])

    @patch("plotly.offline.get_plotlyjs", return_value="")
    def test_visit_only_links_to_recorded_trials(self, _):
        results = [dict(name="pursuit", duration_ms=0, pursuit=dict(
            metrics=dict(rmse_px=None), series=[dict(time_ms=1, error_px=2)])),
            dict(name="carriage", legacy=dict(inside_pct=0))]
        write_visit(self.path, {**self.meta, "synthetic": True}, results)
        html, data = _load(self.path / "report.html")
        self.assertIn("Демонстрация · Синтетические данные", html)
        self.assertIn('href="trials/pursuit/report.html"', html)
        self.assertIn('href="trials/carriage/report.html"', html)
        self.assertNotIn('href="trials/rest/report.html"', html)
        self.assertNotIn("не для публикации", html)
        self.assertNotIn("series", data["results"][0]["pursuit"])
        self.assertEqual(data["results"][1]["legacy"]["metrics"]["inside_pct"], 0)

    @patch("plotly.offline.get_plotlyjs", return_value="")
    def test_research_player_retains_replay_and_synchronized_tracks(self, _):
        replay = self.path.parent / "replay.mp4"
        replay.write_bytes(b"abc")
        physics = dict(source="physics", time_ms=22, block_id=1, segment=3,
                       disturbance_x=0, disturbance_y=-4, distance_to_target=1)
        result = dict(name="carriage", legacy={"large": "лишнее"},
                      motor={"series": [dict(time_ms=22, left_goal=0, right_residual=.5)]},
                      attention={"series": [dict(time_ms=22, visual_pct=None)]})
        write_report(self.path, self.meta, [physics], {"research": result}, replay=replay)
        html, data = _load(self.path / "report.html", "session")
        self.assertIn("data:video/mp4;base64,YWJj", html)
        self.assertIn("Общая шкала", html)
        self.assertIn("Внешнее возмущение", html)
        self.assertIn("Исследование · качество", html)
        self.assertNotIn("не для публикации", html)
        frame = dict(zip(data["fields"]["physics"], data["rows"][0], strict=True))
        self.assertEqual((frame["disturbance_x"], frame["disturbance_y"], frame["segment"]), (0, -4, 3))
        extra = data["metrics"]["research"]
        self.assertEqual(extra["motor"]["series"][0]["left_goal"], 0)
        self.assertIsNone(extra["attention"]["series"][0]["visual_pct"])
        self.assertNotIn("legacy", extra)
        self.assertIn("legacy", result)

    @patch("plotly.offline.get_plotlyjs", return_value="")
    def test_spectra_pairs_and_missing_samples(self, _):
        spectra = dict(signals={"gaze_x": dict(frequency_hz=[1], power=[2],
                       spectrogram=dict(time_ms=[1, 2], frequency_hz=[1], power=[[2, None]]))},
                       pairs={"a:b": dict(frequency_hz=[1, 2], coherence=[0, 1], lag_ms=0)})
        write_trial(self.path, dict(name="pursuit", meta=self.meta), dict(name="pursuit", spectra=spectra))
        _, data = _load(self.path / "report.html")
        self.assertEqual(data["result"]["spectra"]["signals"], spectra["signals"])
        self.assertEqual(data["result"]["spectra"]["pairs"], spectra["pairs"])

    @patch("plotly.offline.get_plotlyjs", return_value="")
    def test_comparison_retains_visits_and_separates_demo(self, _):
        partial = dict(self.record, visit_id="v2", features={"carriage.inside_A_pct": 30})
        records = [self.record, partial]
        before = deepcopy(records)
        stats = dict(summary=[dict(group="control", metric="carriage.delta_pp", mean=6, n=1)])
        write_comparison(self.path, records, stats)
        report = self.path / "comparison.html"
        html, data = _load(report)
        self.assertEqual(records, before)
        self.assertEqual(data["stats"], stats)
        self.assertEqual(data["records"][0]["features"]["carriage.delta_pp"], 6)
        self.assertIsNone(data["records"][1]["features"]["carriage.delta_pp"])
        self.assertEqual(data["records"][0]["visual_conditions"], "очки")
        self.assertNotIn("не для публикации", html)
        self.assertIn("не для подвыборки", html)
        self.assertNotIn("Демонстрация ·", html)
        demo = dict(partial, synthetic=True)
        for rows, comparison in (([self.record, demo], stats), ([demo], {"synthetic": False})):
            with self.assertRaises(ValueError):
                write_comparison(self.path, rows, comparison)
        self.assertEqual(report.read_text(encoding="utf-8"), html)
        write_comparison(self.path, [demo], {"synthetic": True})
        self.assertIn("Демонстрация · Синтетические данные", report.read_text(encoding="utf-8"))

    @patch("plotly.offline.get_plotlyjs", return_value="")
    def test_empty_comparison(self, _):
        write_comparison(self.path, [], {})
        html, data = _load(self.path / "comparison.html")
        self.assertEqual(data["records"], [])
        self.assertIn("Нет визитов", html)
        self.assertNotIn("Демонстрация ·", html)


if __name__ == "__main__":
    unittest.main()
