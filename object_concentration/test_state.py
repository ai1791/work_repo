import tempfile
import unittest
from pathlib import Path

import numpy as np

from object_concentration.features import (
    BLINK_TIRED_S,
    FEATURE_NAMES,
    PERCLOS_TIRED,
    EyeSample,
    baseline_pupil,
    fatigue_flag,
    window_features,
)
from object_concentration.gaze import read_eye_table, read_gaze, write_eye_table, write_gaze
from object_concentration.state_model import load_predictor
from object_concentration.state_report import assess, format_state_line, format_state_report

_HZ = 30.0


def _sample(
    t: float,
    x: float | None = 0.5,
    y: float | None = 0.5,
    valid: bool = True,
    openness: float | None = 0.8,
    pupil: float | None = 3.5,
    blink: bool | None = False,
) -> EyeSample:
    return EyeSample(t, x, y, valid, openness, pupil, blink)


def _times(seconds: float, hz: float = _HZ) -> list[float]:
    steps = int(round(seconds * hz))
    return [index / hz for index in range(steps + 1)]


def _tracked(seconds: float, *, pixels: bool) -> list[EyeSample]:
    samples: list[EyeSample] = []
    for index, t in enumerate(_times(seconds)):
        if pixels:
            samples.append(
                _sample(
                    t,
                    x=240.0 + (index % 25),
                    y=120.0 + (index % 12),
                    openness=0.75,
                    pupil=0.04 + 0.01 * ((index % 5) / 5),
                    blink=False,
                )
            )
        else:
            samples.append(
                _sample(
                    t,
                    x=0.35 + 0.15 * ((index % 20) / 20),
                    y=0.45 + 0.08 * ((index % 10) / 10),
                    openness=None,
                    pupil=3.2 + 0.4 * ((index % 8) / 8),
                    blink=None,
                )
            )
    return samples


def _blinks(seconds: float, length: float, openness: float | None) -> list[EyeSample]:
    starts = (1.0, 3.0, 5.0, 7.0)
    samples: list[EyeSample] = []
    for t in _times(seconds):
        blinking = any(start <= t < start + length for start in starts)
        samples.append(_sample(t, x=0.4, y=0.6, openness=openness, pupil=3.5, blink=blinking))
    return samples


class EyeTableTests(unittest.TestCase):
    def test_old_three_column_csv(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.gaze.csv"
            write_gaze(path, [(12, 34), (56, 78)])
            header = path.read_text(encoding="utf-8").splitlines()[0]
            self.assertEqual(header, "frame,x,y")
            self.assertEqual(read_gaze(path), [(12, 34), (56, 78)])
            samples = read_eye_table(path, 10)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0].t, 0.0)
        self.assertEqual(samples[1].t, 0.1)
        self.assertEqual((samples[0].x, samples[0].y), (12, 34))
        self.assertEqual((samples[1].x, samples[1].y), (56, 78))
        for sample in samples:
            self.assertTrue(sample.valid)
            self.assertIsNone(sample.pupil)
            self.assertIsNone(sample.openness)
            self.assertIsNone(sample.blink)

    def test_read_gaze_ignores_extra_columns(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wide.gaze.csv"
            path.write_text(
                "frame,x,y,pupil,openness,blink\n0,4,5,3.2,0.9,1\n1,6,7,4.0,0.2,0\n",
                encoding="utf-8",
            )
            self.assertEqual(read_gaze(path), [(4, 5), (6, 7)])

    def test_eye_table_roundtrip_keeps_numbers_and_gaps(self) -> None:
        fps = 30.0
        samples = [
            _sample(0.0, x=10.5, y=20.25, openness=0.8, pupil=3.5, blink=False),
            _sample(1.0 / fps, x=None, y=None, valid=False, openness=None, pupil=None, blink=None),
            _sample(2.0 / fps, x=11.0, y=22.5, openness=0.0, pupil=0.0, blink=True),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.csv"
            write_eye_table(path, samples, fps)
            header = path.read_text(encoding="utf-8").splitlines()[0]
            self.assertEqual(header, "frame,x,y,pupil,openness,blink")
            restored = read_eye_table(path, fps)
        self.assertEqual(len(restored), 3)
        self.assertEqual(restored[0].t, 0.0)
        self.assertEqual(restored[0].x, 10.5)
        self.assertEqual(restored[0].y, 20.25)
        self.assertAlmostEqual(restored[0].openness, 0.8)
        self.assertAlmostEqual(restored[0].pupil, 3.5)
        self.assertFalse(restored[0].blink)
        self.assertTrue(restored[0].valid)
        self.assertIsNone(restored[1].x)
        self.assertIsNone(restored[1].y)
        self.assertIsNone(restored[1].pupil)
        self.assertIsNone(restored[1].openness)
        self.assertIsNone(restored[1].blink)
        self.assertFalse(restored[1].valid)
        self.assertEqual(restored[2].t, 2.0 / fps)
        self.assertEqual(restored[2].x, 11.0)
        self.assertEqual(restored[2].y, 22.5)
        self.assertIsNotNone(restored[2].openness)
        self.assertAlmostEqual(restored[2].openness, 0.0)
        self.assertIsNotNone(restored[2].pupil)
        self.assertAlmostEqual(restored[2].pupil, 0.0)
        self.assertTrue(restored[2].blink)
        self.assertTrue(restored[2].valid)


class FeatureTests(unittest.TestCase):
    def test_feature_names_and_thresholds(self) -> None:
        self.assertEqual(
            tuple(FEATURE_NAMES),
            (
                "gaze_speed",
                "fixation_duration_s",
                "saccade_rate",
                "gaze_dispersion",
                "blink_rate",
                "blink_duration_s",
                "eye_openness",
                "low_open_ratio",
                "pupil_z",
                "pupil_z_velocity",
                "invalid_ratio",
            ),
        )
        self.assertEqual(BLINK_TIRED_S, 0.4)
        self.assertEqual(PERCLOS_TIRED, 0.15)

    def test_baseline_pupil_median_of_first_30_seconds(self) -> None:
        early = [_sample(float(index), pupil=value) for index, value in enumerate((10.0, 20.0, 30.0, 40.0, 50.0))]
        late = _sample(100.0, pupil=999.0)
        self.assertAlmostEqual(baseline_pupil(early + [late]), 30.0)
        self.assertIsNone(baseline_pupil(early[:4]))
        empty = [_sample(float(index), pupil=None) for index in range(8)]
        self.assertIsNone(baseline_pupil(empty))

    def test_short_window_has_no_features_or_fatigue(self) -> None:
        samples = _tracked(5.0, pixels=True)
        self.assertLess(samples[-1].t - samples[0].t, 10.0)
        self.assertIsNone(window_features(samples, None))
        self.assertIsNone(fatigue_flag(samples))
        result = assess(samples)
        self.assertFalse(result["ready"])
        self.assertEqual(format_state_line(result), "состояние: ещё мало данных")

    def test_tobii_and_webcam_vectors_have_length_11(self) -> None:
        for source, samples in (
            ("tobii", _tracked(10.0, pixels=False)),
            ("webcam", _tracked(10.0, pixels=True)),
        ):
            with self.subTest(source=source):
                self.assertGreaterEqual(samples[-1].t - samples[0].t, 10.0)
                vector = window_features(samples, None)
                self.assertIsInstance(vector, np.ndarray)
                self.assertEqual(vector.shape, (11,))

    def test_pupil_z_is_nan_without_baseline(self) -> None:
        vector = window_features(_tracked(10.0, pixels=True), None)
        self.assertIsInstance(vector, np.ndarray)
        names = tuple(FEATURE_NAMES)
        self.assertTrue(np.isnan(vector[names.index("pupil_z")]))
        self.assertTrue(np.isnan(vector[names.index("pupil_z_velocity")]))
        for name in names:
            if name in ("pupil_z", "pupil_z_velocity"):
                continue
            self.assertTrue(np.isfinite(vector[names.index(name)]), name)

    def test_long_blinks_mean_fatigue_short_blinks_do_not(self) -> None:
        tired = _blinks(10.0, length=0.5, openness=None)
        result = assess(tired)
        self.assertTrue(fatigue_flag(tired))
        self.assertTrue(result["fatigue"])
        self.assertIn("не выход сети", format_state_report(result, 1))
        fresh = _blinks(10.0, length=0.1, openness=1.0)
        self.assertFalse(fatigue_flag(fresh))

    def test_missing_blink_and_openness(self) -> None:
        samples = [_sample(t, x=0.5, y=0.4, openness=None, pupil=3.0, blink=None) for t in _times(10.0)]
        self.assertIsNone(fatigue_flag(samples))
        text = format_state_report(assess(samples), 1)
        self.assertIn("нет данных по морганию или открытости глаза", text)

    def test_invalid_gaps_keep_vector_shape(self) -> None:
        samples: list[EyeSample] = []
        for t in _times(10.0):
            invalid = 4.0 <= t < 6.0
            samples.append(
                _sample(
                    t,
                    x=180.0 + t,
                    y=90.0,
                    valid=not invalid,
                    openness=0.8,
                    pupil=3.4,
                    blink=False,
                )
            )
        vector = window_features(samples, 3.4)
        self.assertIsInstance(vector, np.ndarray)
        self.assertEqual(vector.shape, (11,))
        ratio = vector[tuple(FEATURE_NAMES).index("invalid_ratio")]
        self.assertGreater(float(ratio), 0.0)


class StateReportTests(unittest.TestCase):
    def test_assess_without_weights(self) -> None:
        import object_concentration.state_report as report
        from unittest import mock

        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(load_predictor(folder))
        report._predictor_loaded = False
        report._cached_predictor = None
        report._affect_loaded = False
        report._cached_affect = None
        with (
            mock.patch.object(report, "load_predictor", return_value=None),
            mock.patch.object(report, "load_affect", return_value=None),
        ):
            result = assess(_tracked(10.0, pixels=True))
        for key in ("ready", "label", "probability", "fatigue", "weights", "affect", "affect_weights"):
            self.assertIn(key, result)
        self.assertTrue(result["ready"])
        self.assertFalse(result["weights"])
        self.assertFalse(result["affect_weights"])
        self.assertIsNone(result["label"])
        self.assertIsNone(result["affect"])
        text = format_state_report(result, 2)
        self.assertIn("Состояние: недоступно, нет весов", text)
        self.assertIn("По лекции: недоступно, нет весов", text)


if __name__ == "__main__":
    unittest.main()
