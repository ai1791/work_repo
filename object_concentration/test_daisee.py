import tempfile
import unittest
from pathlib import Path

import numpy as np

from object_concentration.features import FEATURE_NAMES, EyeSample
from object_concentration.state_model import load_affect, save_affect_model
from object_concentration.state_report import format_state_line, format_state_report
from object_concentration.train_daisee import (
    CLASS_NAMES,
    binary_counts,
    features_from_track,
    fit_binary,
    labels_of_row,
    missing_archive_message,
    positive_targets,
    subject_of_clip,
)


def _series(seconds: float = 10.0, step: float = 1.0 / 15.0) -> list[EyeSample]:
    samples = []
    t = 0.0
    index = 0
    while t <= seconds + 1e-9:
        samples.append(
            EyeSample(
                t=t,
                x=0.4 + 0.001 * index,
                y=0.45,
                valid=True,
                openness=0.7,
                pupil=0.05,
                blink=False,
            )
        )
        index += 1
        t += step
    return samples


class DaiseeTests(unittest.TestCase):
    def test_subject_and_positive_level(self) -> None:
        self.assertEqual(subject_of_clip("1100011002.avi"), "110001")
        labels = labels_of_row(
            {"Boredom": "1", "Engagement": "3", "Confusion": "2", "Frustration": "0"}
        )
        self.assertEqual(positive_targets(labels).tolist(), [0.0, 1.0, 1.0, 0.0])
        self.assertEqual(CLASS_NAMES[1], "не понимает")

    def test_track_becomes_one_window(self) -> None:
        vector = features_from_track(_series())
        self.assertIsInstance(vector, np.ndarray)
        self.assertEqual(vector.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.isfinite(vector).all())

    def test_two_heads_can_both_be_positive(self) -> None:
        count = 80
        column = np.linspace(-2.0, 2.0, count)
        features = np.column_stack([column, column, np.zeros((count, 9))])
        target = np.zeros((count, 2), dtype=np.float64)
        target[:, 0] = column > 0
        target[:, 1] = column > 0
        weights, bias = fit_binary(features, target)
        scores = 1.0 / (1.0 + np.exp(-(features @ weights.T + bias)))
        self.assertGreater(scores[-1, 0], 0.8)
        self.assertGreater(scores[-1, 1], 0.8)
        self.assertLess(scores[0, 0], 0.2)
        tp, fp, fn, tn = binary_counts(target[:, 0], scores[:, 0])
        self.assertGreater(tp, fn)
        self.assertGreater(tn, fp)

    def test_affect_file_is_not_the_workload_model(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.assertIsNone(load_affect(path))
            save_affect_model(
                path,
                feature_names=list(FEATURE_NAMES),
                classes=["скука", "не понимает"],
                mean=np.zeros(11),
                std=np.ones(11),
                coef=np.zeros((2, 11)),
                intercept=np.array([2.0, 2.0]),
                positive_at=2,
            )
            model = load_affect(path)
            self.assertIsNotNone(model)
            scored = model.predict(np.zeros(11))
            self.assertEqual([name for name, _probability in scored], ["скука", "не понимает"])
            self.assertGreater(scored[0][1], 0.5)
            self.assertGreater(scored[1][1], 0.5)
            self.assertFalse((path / "state.json").exists())

    def test_report_names_the_lecture_source(self) -> None:
        result = {
            "ready": True,
            "label": "высокая нагрузка",
            "probability": 0.42,
            "fatigue": False,
            "weights": True,
            "affect_weights": True,
            "affect": (("скука", 0.7), ("не понимает", 0.22), ("вовлечённость", 0.81), ("фрустрация", 0.05)),
        }
        text = format_state_report(result, 3)
        self.assertIn("Состояние: высокая нагрузка (0.42), окон: 3", text)
        self.assertIn("По лекции: скука 0.70, не понимает 0.22, вовлечённость 0.81, фрустрация 0.05", text)
        self.assertIn("Усталость: нет", text)
        line = format_state_line(result)
        self.assertIn("состояние: высокая нагрузка 0.42", line)
        self.assertIn("по лекции: скука 0.70", line)
        self.assertIn("усталость: нет", line)

    def test_missing_archive_names_daisee(self) -> None:
        text = missing_archive_message("data/daisee")
        self.assertIn("DAiSEE", text)
        self.assertIn("COLET", text)


if __name__ == "__main__":
    unittest.main()
