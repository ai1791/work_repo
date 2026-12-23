"""Тесты автономного отчёта без камеры, графического окна и сети."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from object_concentration.exercise_report import _payload, write_report


def unpack(data):
    """Восстановить строки из компактной шкалы так же, как читатель HTML."""
    return [dict(zip(data["fields"][row[0]], row, strict=True)) for row in data["rows"]]


class ExerciseReportTests(unittest.TestCase):
    def test_offline_report_and_untrusted_text(self):
        detail = '</script><script src="https://example.invalid/a"></script> \x00 Данные'
        metadata = {"synthetic": True, "status": "interrupted", "order": "ABBA"}
        metrics = {"comparison": {"summary": detail, "comparable": False}}
        timeline = [{"source": "events", "time_ms": 0, "event": "pause", "detail": detail}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "сессия"
            write_report(path, metadata, timeline, metrics)
            html = (path / "report.html").read_text(encoding="utf-8")
            self.assertEqual([p.name for p in path.iterdir()], ["report.html"])

        self.assertTrue(html.startswith('<!doctype html>\n<html lang="ru">'))
        self.assertNotIn(detail, html)
        self.assertNotRegex(html, r"(?i)<script\s+src=")
        self.assertIn("Синтетические данные", html)
        self.assertIn("экспериментальная оценка", html)
        self.assertIn("Нет данных", html)
        self.assertEqual(html.count("plotly.js v"), 1)
        payload = html.split('<script id="session" type="application/json">')[1].split("</script>")[0]
        data = json.loads(payload)
        self.assertTrue(data["meta"]["synthetic"])
        self.assertEqual(unpack(data)[0]["detail"], detail)
        self.assertEqual(data["metrics"], metrics)

    def test_empty_session_without_gaze(self):
        with tempfile.TemporaryDirectory() as tmp, patch("plotly.offline.get_plotlyjs", return_value=""):
            path = Path(tmp)
            write_report(path, {}, [], {})
            html = (path / "report.html").read_text(encoding="utf-8")
            self.assertIn('"rows":[]', html)
            self.assertIn("Общая шкала", html)

    def test_gaps_are_not_zero_and_invalid_gaze_is_not_drawn(self):
        invalid = dict(source="gaze", time_ms=50, gaze_valid=False, filtered_x=10,
                       filtered_y=11, segment=5, fixation_id=3, on_object=True)
        rows = [
            dict(source="gaze", time_ms=0, gaze_valid=True, filtered_x=0, filtered_y=0,
                 gaze_speed_px_s=float("inf")),
            invalid,
            dict(source="scores", time_ms=50, concentration_score=float("nan")),
            dict(source="physics", time_ms=None),
        ]
        data = json.loads(_payload({}, rows, {"mean_score": float("nan"), "periods": [(0, 50)]}))
        first, second, third = unpack(data)
        self.assertEqual((first["filtered_x"], first["filtered_y"]), (0, 0))
        self.assertIsNone(first["gaze_speed_px_s"])
        self.assertEqual((second["time_ms"], second["segment"]), (50, 5))
        for key in ("filtered_x", "filtered_y", "on_object", "fixation_id"):
            self.assertIsNone(second[key])
        self.assertIsNone(third["concentration_score"])
        self.assertEqual(data["metrics"], {"mean_score": None, "periods": [[0, 50]]})
        self.assertEqual(invalid["filtered_x"], 10)

    def test_shared_boundary_and_same_time_commands(self):
        # Две руки, последнее измерение блока и сброс следующего не сливаются.
        base = dict(block_id=1, time_ms=30_000, feedback_enabled=True, object_x=23)
        rows = [
            dict(base, source="physics", object_inside=False),
            dict(base, source="controls", input_event="release", hand="left", x=0, y=0),
            dict(base, source="controls", input_event="release", hand="right", x=0, y=0),
            dict(base, source="scores", concentration_score=0),
            dict(base, source="physics", block_id=2, feedback_enabled=False, object_inside=True),
        ]
        restored = unpack(json.loads(_payload({}, rows, {})))
        self.assertEqual([r["block_id"] for r in restored], [1, 1, 1, 1, 2])
        self.assertEqual([r.get("hand") for r in restored[1:3]], ["left", "right"])
        self.assertEqual(restored[3]["concentration_score"], 0)
        self.assertNotIn("object_x", restored[1])
        self.assertFalse(restored[-1]["feedback_enabled"])

    def test_compact_session(self):
        # Около двух минут: длинные повторяемые поля общей шкалы не должны попасть в HTML.
        row = dict(source="physics", block_id=1, feedback_enabled=True, distance_to_target=9.5,
                   object_x=600, object_y=310, disturbance_id=0, object_inside=True,
                   left_x=0, left_y=1, right_x=0, right_y=-1, detail="лишнее" * 100)
        data = _payload({}, [dict(row, time_ms=i * 6) for i in range(20_000)], {})
        self.assertNotIn("лишнее", data)
        self.assertEqual(data.count('"distance_to_target"'), 1)
        self.assertEqual(len(json.loads(data)["rows"]), 20_000)
        self.assertLess(len(data.encode("utf-8")), 2_000_000)

    def test_failed_generation_keeps_existing_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            report = path / "report.html"
            report.write_text("Прежний отчёт", encoding="utf-8")
            with patch("plotly.offline.get_plotlyjs", return_value=None), self.assertRaises(TypeError):
                write_report(path, {}, [], {})
            self.assertEqual(report.read_text(encoding="utf-8"), "Прежний отчёт")
            self.assertEqual(list(path.iterdir()), [report])


if __name__ == "__main__":
    unittest.main()
