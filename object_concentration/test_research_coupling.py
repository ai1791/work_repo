import tempfile
import unittest
from pathlib import Path

from .research_coupling import analyze_coupling
from .research_pdf import write_pdf


class CouplingAndPdf(unittest.TestCase):
    def test_residual_is_not_labelled_and_gaps_stay_empty(self):
        gaze = [dict(time_ms=t, block_id=1, gaze_x=10 + t / 50, gaze_y=20,
                     gaze_valid=t != 200, blink=False, gaze_speed_px_s=None if t < 40 else 400,
                     fast_shift=t == 400)
                for t in range(0, 500, 20)]
        physics = [dict(time_ms=t, block_id=1, object_x=12, object_y=20) for t in range(0, 500, 8)]
        motor = dict(series=[dict(time_ms=t, block_id=1, left_residual=0.2, right_residual=0.1,
                                  left_magnitude=0.3, right_magnitude=0.0) for t in range(0, 500, 8)])
        trial = dict(name="carriage", meta=dict(width=800, analysis={}), gaze=gaze,
                     physics=physics, events=[dict(event="disturbance_start", time_ms=100)],
                     stimulus=[])
        result = analyze_coupling(trial, motor, {})
        self.assertIsNone(result["series"][10]["gaze_delta_px"])
        self.assertIsNotNone(result["metrics"]["mean_gaze_speed_px_s"])
        self.assertTrue(any("не определяет болезнь" in note for note in result["notes"]))
        self.assertNotIn("diagnosis", result["metrics"])

    def test_pdf_contains_pages(self):
        folder = Path(tempfile.mkdtemp())
        result = dict(name="carriage", attention=dict(metrics=dict(onset_ms=100, peak_ms=200, peak_pct=80),
                                                     series=[dict(time_ms=t, block_id=1, visual_pct=70)
                                                             for t in range(0, 400, 100)]),
                      coupling=dict(metrics={}, series=[dict(time_ms=t, block_id=1, residual=0.1,
                                                            gaze_speed_px_s=100, gaze_delta_px=12,
                                                            stopped=False) for t in range(0, 400, 20)],
                                    spectra={}),
                      scores=[dict(time_ms=t, concentration_score=60) for t in range(0, 400, 100)])
        path = write_pdf(folder, {"synthetic": True}, [result])
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 1000)
        self.assertTrue(path.read_bytes().startswith(b"%PDF"))
