"""Сквозная проверка команд в изолированном каталоге без реальных устройств."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .__main__ import main
from .capture import CaptureAborted
from .research_attention import analyze_attention
from .research_pipeline import analyze_visit, read_json
from .research_signals import signal
from .research_spectra import spectrum
from .research_store import Store


class ResearchIntegration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root)
        js = patch("plotly.offline.get_plotlyjs", return_value="")
        js.start()
        self.addCleanup(js.stop)

    def demo(self, *args):
        main(["research", "--root", str(self.root), "--demo", "--quick",
              "--seed", "71", "--no-video", *args])

    def test_labels_never_enter_analysis_and_exclusions_are_local(self):
        for arm in ("1", "2"):
            self.demo("--demo-arm", arm)
        a, b = self.store.visits("pilot", True)
        self.assertNotEqual(a["group"], b["group"])
        first, second = (read_json(v["path"] / "metrics.json") for v in (a, b))
        self.assertEqual(first, second)
        self.assertEqual(len(first["trials"]), 8)
        self.assertNotIn("rest", first["trials"])
        self.assertIsNotNone(first["features"]["carriage.B.visual_pct"])
        self.assertTrue((a["path"] / "report.pdf").is_file())
        rows = (a["path"] / "trials" / "carriage" / "observation.csv").read_text(encoding="utf-8-sig").splitlines()
        self.assertIn("wall_ns", rows[0])
        self.assertIn("left_pressed", rows[0])
        self.assertIn("object_x", rows[0])
        self.assertGreater(len(rows), 10)
        self.assertIsNone(first["features"]["fixation_before.eyes.candidate_count"])
        for meta in a["path"].rglob("metadata.json"):
            self.assertNotIn("group", read_json(meta))
            self.assertNotIn("demo-1", meta.read_text(encoding="utf-8"))
        self.assertEqual(analyze_visit(a["path"], None), first)
        self.store.exclude_trial(a["path"], "pursuit", "Потеря цели")
        self.assertEqual(self.store.excluded_trials(a["path"]), {"pursuit"})
        cmd = ["compare-groups", "--root", str(self.root)]
        main(cmd)
        self.assertFalse((self.root / "reports").exists())
        main(cmd + ["--demo"])
        stats = read_json(self.root / "reports/pilot/demo/statistics.json")
        self.assertTrue(stats["synthetic"])
        groups = {row["group"]: row["n"] for row in stats["summary"]
                  if row["metric"] == "pursuit.pursuit.rmse_px"}
        self.assertEqual(groups, {"demo-1": 0, "demo-2": 1})

    def test_no_camera_or_joystick(self):
        self.demo("--no-gaze", "--input", "keyboard")
        visit, = self.store.visits("pilot", True)
        data = read_json(visit["path"] / "metrics.json")
        self.assertEqual(data["tracker"], "none")
        self.assertIsNone(data["features"]["carriage.attention.visual_pct"])
        self.assertIsNone(data["features"]["carriage.pursuit.rmse_px"])
        self.assertIsNotNone(data["features"]["carriage.inside_B_pct"])

    def test_early_stop_can_be_reprocessed_but_is_not_eligible(self):
        with patch("object_concentration.research_signals.simulate", side_effect=CaptureAborted("Стоп")):
            self.demo("--trial", "carriage")
        path, = (self.root / "participants").glob("p_*/v_*")
        self.assertEqual(self.store.visit_info(path)["status"], "aborted")
        self.assertEqual(analyze_visit(path, None)["features"], {})
        self.assertFalse(self.store.visits("pilot", True))

    def test_sparse_data_cannot_become_perfect_attention(self):
        trial = dict(name="carriage", meta=dict(width=100, height=100, research_trial="carriage"),
                     gaze=[dict(block_id=1, time_ms=t, gaze_x=50, gaze_y=50, gaze_valid=True)
                           for t in range(0, 3000, 50)],
                     events=[dict(event="block_end", block_id=1, time_ms=30000)])
        self.assertIsNone(analyze_attention(trial)["metrics"]["visual_pct"])

    def test_signal_without_clinical_parameters(self):
        for seed in (7, 301, 4001):
            time, values, f = signal("irregular", seed=seed, amplitude=2)
            measured = spectrum(time, values)
            self.assertAlmostEqual(measured["dominant_hz"], f, places=3)
            self.assertAlmostEqual(measured["amplitude"], 2, places=3)
        with self.assertRaises(ValueError):
            signal("sine", rate=60, frequency=31)
