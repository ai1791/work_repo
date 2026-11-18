import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from object_concentration.train_state import (
    CLASS_ORDER,
    _samples_for_task,
    _windows,
    main,
    missing_archive_message,
)


def _gaze(seconds: float, hz: float = 60.0) -> pd.DataFrame:
    count = int(seconds * hz)
    times = 1000.0 + np.arange(count) / hz
    return pd.DataFrame(
        {
            "gaze_timestamp": times,
            "confidence": np.ones(count),
            "norm_pos_x": np.full(count, 0.4),
            "norm_pos_y": np.full(count, 0.6),
        }
    )


def _pupil(seconds: float, hz: float = 60.0) -> pd.DataFrame:
    count = int(seconds * hz)
    times = 1000.0 + np.arange(count) / hz
    return pd.DataFrame(
        {
            "pupil_timestamp": times,
            "confidence": np.ones(count),
            "diameter": np.full(count, 3.2),
        }
    )


def _blinks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "start_timestamp": [1001.0, 1004.0],
            "duration": [0.12, 0.5],
            "end_timestamp": [1001.12, 1004.5],
        }
    )


class ColetLoaderTests(unittest.TestCase):
    def test_missing_directory_names_colet(self) -> None:
        message = missing_archive_message("data/colet")
        self.assertIn("COLET", message)
        self.assertIn("data/colet", message)
        self.assertNotIn("Zhou", message)
        with tempfile.TemporaryDirectory() as folder:
            code = main(["--data", str(Path(folder) / "missing")])
        self.assertEqual(code, 1)

    def test_task_becomes_ten_second_windows(self) -> None:
        samples = _samples_for_task(_gaze(12.0), _pupil(12.0), _blinks())
        self.assertGreater(len(samples), 60)
        self.assertTrue(any(sample.blink for sample in samples))
        self.assertTrue(all(sample.pupil is not None for sample in samples[:10]))
        made, empty = _windows(samples, 3.2, "01", 0, CLASS_ORDER[0])
        self.assertGreaterEqual(len(made), 2)
        self.assertEqual(empty, 0)
        self.assertEqual(made[0].class_name, "низкая нагрузка")
        self.assertEqual(made[0].features.shape, (11,))
        self.assertTrue(np.isfinite(made[0].features).all())


if __name__ == "__main__":
    unittest.main()
