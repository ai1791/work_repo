"""Проверки на безразмерных гармониках сетки и случайных данных, без клинических полос."""

import json
import unittest
from copy import deepcopy

import numpy as np
from scipy import signal

from object_concentration.research_spectra import analyze_spectra, spectrum


def _wave(n=512, irregular=False):
    """Масштаб и номер гармоники — из генератора, частота определяется часами."""
    rng = np.random.default_rng(n)
    bins = rng.integers(4, n // 2 - 4)
    scale = abs(rng.normal())
    dt = 1000 / np.sqrt(n)
    positions = np.arange(n, dtype=float)
    if irregular:
        positions += rng.uniform(-.2, .2, n)
    times = positions * dt
    values = scale * np.sin(2 * np.pi * bins * positions / n)
    return times, values, bins * 1000 / (n * dt), scale


def _rows(t, x, *fields):
    return [dict(time_ms=float(time), block_id=1, segment=1, gaze_valid=True,
                 **dict.fromkeys(fields, float(value))) for time, value in zip(t, x)]


class SpectrumTests(unittest.TestCase):
    def test_frequency_amplitude_units_and_welch(self):
        t, x, hz, amplitude = _wave()
        spec = spectrum(t, x)
        self.assertEqual(spec["quality"], "ok")
        self.assertAlmostEqual(spec["dominant_hz"], hz, places=5)
        self.assertAlmostEqual(spec["amplitude"], amplitude, places=5)
        self.assertAlmostEqual(spec["rms"], np.sqrt(np.mean(x ** 2)))
        self.assertAlmostEqual(spec["autocorrelation"]["correlation"][0], 1)
        self.assertAlmostEqual(spec["peaks"][0]["frequency_hz"], hz)
        self.assertGreater(spec["width_hz"], 0)
        self.assertGreater(spec["stability"], .99)
        self.assertGreater(spec["snr_db"], 0)
        self.assertTrue(0 <= spec["entropy"] <= 1)
        self.assertIsNone(spec["lomb_scargle"])
        fw, psd = signal.welch(signal.detrend(x), fs=1000 / t[1], window="hann",
                               nperseg=len(t) // 4, detrend=False)
        np.testing.assert_allclose(spec["frequency_hz"], fw)
        np.testing.assert_allclose(spec["power"], psd, atol=1e-12)
        stft = spec["spectrogram"]
        self.assertEqual(np.shape(stft["power"]), (len(fw), len(stft["time_ms"])))
        np.testing.assert_allclose(np.mean(stft["power"], axis=1), psd, atol=1e-12)
        scaled = spectrum(t * 3, x * 2 + t)
        self.assertAlmostEqual(scaled["dominant_hz"], hz / 3, places=5)
        self.assertAlmostEqual(scaled["amplitude"], 2 * amplitude, places=5)
        json.dumps(spec, allow_nan=False)

    def test_irregular_uses_original_times(self):
        t, x, hz, amplitude = _wave(1024, irregular=True)
        spec = spectrum(t, x)
        self.assertEqual(spec["quality"], "ok")
        self.assertAlmostEqual(spec["dominant_hz"], hz, places=5)
        self.assertAlmostEqual(spec["amplitude"], amplitude, places=5)
        ls = spec["lomb_scargle"]
        self.assertAlmostEqual(ls["frequency_hz"][np.argmax(ls["power"])], hz,
                               delta=spec["resolution_hz"])
        json.dumps(spec, allow_nan=False)

    def test_missing_values_and_clock_discontinuities(self):
        t, x, _, _ = _wave(128)
        for bad in (None, np.nan, np.inf):
            values = x.tolist()
            values[50] = bad
            spec = spectrum(t, values)
            self.assertEqual(spec["fragments"], 2)
            self.assertEqual(spec["start_ms"], t[51])
            self.assertEqual(spec["samples"], 77)
            json.dumps(spec, allow_nan=False)
        for change in (t[1] * 10, -t[1] * 2):
            shifted = t.copy()
            shifted[80:] += change
            spec = spectrum(shifted, x)
            self.assertEqual(spec["samples"], 80)
            self.assertEqual(spec["end_ms"], t[79])

    def test_quality_gate(self):
        t, x, _, _ = _wave()
        rng = np.random.default_rng(0)
        switched = x.copy()
        switched[len(t) // 2:] = 0
        for values in ([], [None], [0], x[:63], np.ones(len(t)), t, rng.normal(size=len(t)),
                       switched, np.sin(2 * np.pi * t / t[-1])):
            spec = spectrum(t[:len(values)], values)
            self.assertIsNone(spec["dominant_hz"], spec["quality"])
            self.assertIsNone(spec["amplitude"])
            json.dumps(spec, allow_nan=False)
        with self.assertRaises(ValueError):
            spectrum([0], [])

    def test_short_noise_peak_selection(self):
        rng = np.random.default_rng(820)
        for n in (64, 128):
            for x in rng.normal(size=(100, n)):
                self.assertIsNone(spectrum(np.arange(n), x)["dominant_hz"])

    def test_bounded_large_result(self):
        t, x, _, _ = _wave(15000, irregular=True)
        spec = spectrum(t, x)
        self.assertLessEqual(len(spec["power"]), 256)
        self.assertLessEqual(len(spec["fft"]["amplitude"]), 256)
        self.assertLessEqual(len(spec["spectrogram"]["power"]), 96)
        self.assertLessEqual(len(spec["lomb_scargle"]["power"]), 384)
        self.assertLess(len(json.dumps(spec, allow_nan=False)), 100000)


class ChannelTests(unittest.TestCase):
    def test_no_hand_spectrum_without_regular_measurements(self):
        t, x, _, _ = _wave()
        raw = [dict(r, hand="left", axis="x") for r in _rows(t, x, "raw_x", "value")]
        controls = [dict(r, hand="right", input_event="change") for r in _rows(t, x, "x")]
        for device, flag in (("keyboard", True), ("joystick", False), ("joystick", "false")):
            trial = dict(raw=raw, controls=controls,
                         meta=dict(input=device, equipment=dict(raw_regular=flag)))
            result = analyze_spectra(trial, {})
            self.assertEqual(result["signals"], {})
            self.assertEqual(result["pairs"], {})
        self.assertEqual(analyze_spectra({}, {})["metrics"], {})

    def test_pairs_sign_and_sources(self):
        t, x, _, _ = _wave()
        rng = np.random.default_rng(43)
        x = x + rng.normal(size=len(x))
        y = np.roll(x, 3)
        left = [dict(r, hand="left", axis="x") for r in _rows(t, x, "raw_x", "raw_y")]
        right = [dict(r, hand="right", axis="x") for r in _rows(t, y, "value")]
        trial = dict(meta=dict(input="joystick", equipment=dict(raw_regular=True)),
                     raw=[r for pair in zip(left, right) for r in pair],
                     physics=_rows(t, x, "disturbance_x", "object_x"),
                     stimulus=_rows(t, x, "x"),
                     gaze=_rows(t, y, "gaze_x", "head_x", "left_eye_x", "right_eye_x"))
        motor = dict(series=_rows(t, y, "left_residual", "right_residual"))
        before = deepcopy((trial, motor))
        result = analyze_spectra(trial, motor)
        self.assertEqual((trial, motor), before)
        for name in ("left_raw_x:right_raw_x", "stimulus_x:gaze_x", "disturbance_x:right_raw_x",
                     "object_x:gaze_x", "left_raw_x:left_residual"):
            pair = result["pairs"][name]
            self.assertAlmostEqual(pair["lag_ms"], 3 * t[1])
            self.assertGreater(pair["correlation"], .9)
            self.assertGreater(pair["joint_coherence"], .9)
            phase = -2 * np.pi * pair["joint_peak_hz"] * 3 * t[1] / 1000
            self.assertAlmostEqual(np.angle(np.exp(1j * (pair["joint_phase_rad"] - phase))),
                                   0, delta=.2)
            self.assertEqual(len(pair["phase_rad"]), len(pair["coherence"]))
            self.assertTrue(all(0 <= c <= 1 for c in pair["coherence"]))
        self.assertIn("head_x:gaze_x", result["pairs"])
        self.assertIn("left_eye_x:right_eye_x", result["pairs"])
        json.dumps(result, allow_nan=False)

    def test_pauses_segments_blocks_blinks_and_pair_gaps(self):
        t, x, _, _ = _wave(256)
        gaze = _rows(t, x, "gaze_x", "head_x")
        for row in gaze[120:]:
            row["segment"] = 2
        for row in gaze[200:]:
            row["block_id"] = 2
        gaze[160]["blink"] = True
        trial = dict(gaze=gaze, events=[dict(event="pause", time_ms=t[60])])
        result = analyze_spectra(trial, {})
        self.assertEqual(result["signals"]["gaze_x"]["fragments"], 5)
        self.assertEqual(result["signals"]["gaze_x"]["quality"], "short")
        self.assertEqual(result["signals"]["head_x"]["samples"], 80)
        self.assertNotIn("head_x:gaze_x", result["pairs"])

    def test_pair_different_rates_and_weak_correlation(self):
        t, _, _, _ = _wave(1024)
        rng = np.random.default_rng(73)
        x = rng.normal(size=len(t))
        gaze = _rows(t[::2], np.roll(x, 4)[::2], "gaze_x")
        obj = _rows(t, x, "object_x")
        result = analyze_spectra(dict(gaze=gaze, display=obj), {})
        pair = result["pairs"]["object_x:gaze_x"]
        self.assertAlmostEqual(pair["lag_ms"], 4 * t[1])
        self.assertLessEqual(max(pair["frequency_hz"]), 500 / (2 * t[1]) + 1e-8)
        independent = _rows(t, rng.normal(size=len(t)), "gaze_x")
        result = analyze_spectra(dict(gaze=independent, display=obj), {})
        self.assertIsNone(result["pairs"]["object_x:gaze_x"]["lag_ms"])

    def test_background_stimulus_and_webcam(self):
        t, x, hz, _ = _wave()
        gaze = _rows(t, x, "gaze_x")
        reference = analyze_spectra(dict(name="equipment", gaze=gaze), {})["signals"]
        self.assertIsNone(reference["gaze_x"]["independent_hz"])
        trial = dict(gaze=gaze, stimulus=[dict(r, axis="x", frequency_hz=hz)
                                         for r in _rows(t, x, "x")],
                     meta=dict(tracker="mediapipe", equipment=dict(background=reference)))
        result = analyze_spectra(trial, {})
        spec = result["signals"]["gaze_x"]
        self.assertIn("background", spec["matches"])
        self.assertIn("stimulus", spec["matches"])
        self.assertEqual(spec["role"], "webcam_technical")
        self.assertIsNone(spec["independent_hz"])
        self.assertAlmostEqual(spec["dominant_hz"], hz, places=5)
        self.assertTrue(any("веб-камеры" in note for note in result["notes"]))


if __name__ == "__main__":
    unittest.main()
