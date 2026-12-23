"""Проверки слежения: лаг, оси, пропуски и события каретки."""

import json
import math
import unittest

from object_concentration.research_pursuit import analyze_pursuit, estimate_lag


def _meta(**analysis):
    return {"width": 1000, "height": 500, "analysis": analysis}


def _signal(t, delay=0.0):
    u = (t - delay) / 1000
    return 180 * math.sin(2 * math.pi * 0.6 * u) + 40 * math.sin(2 * math.pi * 1.1 * u)


class LagTests(unittest.TestCase):
    def test_delay_lead_and_zero(self):
        times = list(range(0, 4000, 10))
        target = [_signal(t) for t in times]
        for delay in (90, -35, 0):
            gaze = [_signal(t, delay) for t in times]
            lag = estimate_lag(times, target, gaze)
            self.assertIsNotNone(lag)
            self.assertAlmostEqual(lag, delay, delta=3)

    def test_none_for_missing_and_constant(self):
        times = list(range(0, 2000, 10))
        self.assertIsNone(estimate_lag(times, [0.0] * len(times), [0.0] * len(times)))
        self.assertIsNone(estimate_lag([0, 20, 40], [1, 2, 3], [1, 2, 3]))
        target = [_signal(t) for t in times]
        gaze = [_signal(t, 50) for t in times]
        gaze[40:48] = [None] * 8
        lag = estimate_lag(times, target, gaze)
        self.assertIsNotNone(lag)
        self.assertAlmostEqual(lag, 50, delta=4)

    def test_ambiguous_period_is_none(self):
        times = list(range(0, 4000, 10))
        target = [math.sin(2 * math.pi * 2 * t / 1000) for t in times]
        gaze = [math.sin(2 * math.pi * 2 * (t - 80) / 1000) for t in times]
        self.assertIsNone(estimate_lag(times, target, gaze))

    def test_rejects_bad_time(self):
        with self.assertRaises(ValueError):
            estimate_lag([0, 10, 10], [1, 2, 3], [1, 2, 3])


def _pursuit(delay=80, *, axis="x", invalid=()):
    stimulus, gaze = [], []
    for i, t in enumerate(range(0, 4000, 10)):
        x = 500 + _signal(t)
        y = 250 + (0 if axis == "x" else _signal(t))
        stimulus.append(dict(time_ms=t, block_id=1, kind="pursuit", x=x, y=y,
                             axis=axis, frequency_hz=0.6))
        gx = 500 + _signal(t, delay)
        gy = 250 + (0 if axis == "x" else _signal(t, delay))
        blink = i in invalid
        gaze.append(dict(time_ms=t, block_id=1, segment=1, gaze_x=None if blink else gx,
                         gaze_y=None if blink else gy, gaze_valid=not blink, blink=blink))
    return {"name": "pursuit", "meta": _meta(pursuit_error_px=25, pursuit_hold_ms=80),
            "stimulus": stimulus, "gaze": gaze, "display": [], "physics": [],
            "controls": [], "events": [], "raw": []}


class PursuitTests(unittest.TestCase):
    def test_axes_and_joint_follow_stimulus(self):
        result = analyze_pursuit(_pursuit())
        metrics = result["metrics"]
        self.assertEqual(result["target_source"], "stimulus")
        self.assertAlmostEqual(metrics["x_lag_ms"], 80, delta=4)
        self.assertAlmostEqual(metrics["lag_ms"], 80, delta=4)
        self.assertLess(metrics["x_rmse_px"], 80)
        self.assertGreater(metrics["x_correlation"], 0.8)
        if metrics["x_gain"] is not None:
            self.assertGreater(metrics["x_gain"], 0.7)
        self.assertIsNotNone(metrics["rmse_px"])
        self.assertIsNotNone(metrics["mae_px"])
        self.assertIsNotNone(metrics["max_error_px"])
        self.assertIsNone(metrics["y_lag_ms"])
        self.assertAlmostEqual(metrics["y_rmse_px"], 0, delta=1e-6)
        row = next(r for r in result["series"] if r["error_px"] is not None)
        self.assertEqual(set(row) >= {"time_ms", "block_id", "target_x", "target_y",
                                      "gaze_x", "gaze_y", "error_px"}, True)
        json.dumps(result, allow_nan=False)

    def test_sine_gain_and_phase(self):
        stimulus, gaze = [], []
        for t in range(0, 5000, 10):
            x = 500 + 120 * math.sin(2 * math.pi * 0.5 * t / 1000)
            gx = 500 + 90 * math.sin(2 * math.pi * 0.5 * (t - 100) / 1000)
            stimulus.append(dict(time_ms=t, block_id=1, kind="pursuit", x=x, y=250, axis="x"))
            gaze.append(dict(time_ms=t, block_id=1, segment=1, gaze_x=gx, gaze_y=250,
                             gaze_valid=True, blink=False))
        trial = {"name": "pursuit", "meta": _meta(), "stimulus": stimulus, "gaze": gaze,
                 "display": [], "physics": [], "controls": [], "events": []}
        metrics = analyze_pursuit(trial)["metrics"]
        self.assertAlmostEqual(metrics["x_frequency_hz"], 0.5, delta=0.05)
        self.assertAlmostEqual(metrics["x_gain"], 0.75, delta=0.08)
        self.assertAlmostEqual(metrics["gain"], 0.75, delta=0.08)
        self.assertGreater(metrics["x_phase_lag_deg"], 5)
        self.assertAlmostEqual(metrics["x_lag_ms"], 100, delta=8)

    def test_display_preferred_over_stimulus(self):
        trial = _pursuit(delay=0)
        trial["display"] = [dict(time_ms=r["time_ms"], block_id=1, x=r["x"] + 7, y=r["y"])
                            for r in trial["stimulus"]]
        result = analyze_pursuit(trial)
        self.assertEqual(result["target_source"], "display")
        paired = [r for r in result["series"] if r["error_x_px"] is not None]
        self.assertTrue(paired)
        self.assertAlmostEqual(paired[10]["target_x"], trial["stimulus"][10]["x"] + 7, delta=1e-6)

    def test_loss_is_not_a_break_and_not_interpolated(self):
        trial = _pursuit(delay=0, invalid=range(150, 170))
        result = analyze_pursuit(trial)
        lost = [r for r in result["series"] if r["time_ms"] == 1550][0]
        self.assertIsNone(lost["error_px"])
        self.assertIsNone(lost["gaze_x"])
        self.assertGreaterEqual(result["metrics"]["tracking_loss_count"], 1)
        self.assertEqual(result["metrics"]["break_count"], 0)
        self.assertTrue(result["tracking_losses"])
        self.assertFalse(any(e.get("event") == "catch_up_saccade" for e in result["events"]))

    def test_break_duration_and_recovery(self):
        trial = _pursuit(delay=0)
        for row in trial["gaze"]:
            if 1000 <= row["time_ms"] <= 1400:
                row["gaze_x"] += 80
        result = analyze_pursuit(trial)
        breaks = [e for e in result["events"] if e.get("event") == "pursuit_break"]
        self.assertEqual(len(breaks), 1)
        self.assertEqual(breaks[0]["status"], "recovered")
        self.assertGreaterEqual(breaks[0]["duration_ms"], 300)
        self.assertIsNotNone(breaks[0]["recovery_ms"])
        self.assertEqual(result["metrics"]["tracking_loss_count"], 0)

    def test_other_trial_is_empty(self):
        self.assertEqual(analyze_pursuit({"name": "fixation_before"}), {})

    def test_does_not_mutate_input(self):
        trial = _pursuit()
        before = json.dumps(trial, sort_keys=True)
        analyze_pursuit(trial)
        self.assertEqual(json.dumps(trial, sort_keys=True), before)


def _carriage(hand_first=True):
    physics, display, gaze, controls = [], [], [], []
    for t in range(0, 2500, 10):
        shift = 0 if t < 400 else min(40, (t - 400) * 0.2)
        if t >= 900:
            shift = max(0, 40 - (t - 900) * 0.2)
        inside = shift < 8
        physics.append(dict(time_ms=t, block_id=1, object_x=400 + shift, object_y=200,
                            target_x=400, target_y=200, object_inside=inside,
                            disturbance_id=1 if 400 <= t < 700 else 0,
                            disturbance_x=10 if 400 <= t < 700 else 0, disturbance_y=0,
                            velocity_x=0, velocity_y=0, distance_to_target=shift))
        if t % 20 == 0:
            display.append(dict(time_ms=t + 5, block_id=1, object_x=400 + shift, object_y=200,
                                highlight_active=inside))
        gaze_shift = 0 if t < 520 else shift
        gaze.append(dict(time_ms=t, block_id=1, segment=1, gaze_x=400 + gaze_shift, gaze_y=200,
                         gaze_valid=True, blink=False))
    hand_t = 460 if hand_first else 700
    controls.append(dict(time_ms=hand_t, block_id=1, hand="left", x=-0.4, y=0.0,
                         input_event="press", input_received_time_ms=hand_t,
                         input_applied_time_ms=hand_t + 8, input_latency_ms=8))
    controls.append(dict(time_ms=hand_t + 30, block_id=1, hand="right", x=-0.3, y=0.0,
                         input_event="press", input_received_time_ms=hand_t + 30,
                         input_applied_time_ms=hand_t + 38, input_latency_ms=8))
    return {"name": "carriage", "meta": _meta(pursuit_reaction_px=5, pursuit_error_px=30,
                                               pursuit_stabilize_ms=150),
            "physics": physics, "display": display, "gaze": gaze, "controls": controls,
            "stimulus": [], "events": [], "raw": []}


class CarriageTests(unittest.TestCase):
    def test_uses_displayed_object_not_gap_center(self):
        result = analyze_pursuit(_carriage())
        self.assertEqual(result["target_source"], "display")
        row = next(r for r in result["series"] if r["time_ms"] == 600 and r["target_x"] is not None)
        self.assertNotAlmostEqual(row["target_x"], 400, delta=1)
        self.assertIsNotNone(result["metrics"]["rmse_px"])

    def test_sequence_keeps_hand_before_gaze(self):
        result = analyze_pursuit(_carriage(hand_first=True))
        episode = result["disturbances"][0]
        labels = [step["event"] for step in episode["sequence"]]
        self.assertIn("impulse", labels)
        self.assertIn("object_deviation", labels)
        self.assertIn("left_hand", labels)
        self.assertIn("gaze_change", labels)
        self.assertLess(labels.index("left_hand"), labels.index("gaze_change"))
        self.assertEqual(episode["left_input_latency_ms"], 8)
        self.assertIsNotNone(episode["left_reaction_ms"])
        self.assertIsNotNone(episode["right_reaction_ms"])
        self.assertGreater(episode["right_reaction_ms"], episode["left_reaction_ms"])
        self.assertIsNotNone(episode["return_ms"])
        self.assertIsNotNone(episode["stabilization_ms"])
        self.assertIsNotNone(episode["display_observation_ms"])

    def test_gaze_may_precede_hands(self):
        result = analyze_pursuit(_carriage(hand_first=False))
        labels = [step["event"] for step in result["disturbances"][0]["sequence"]]
        self.assertLess(labels.index("gaze_change"), labels.index("left_hand"))

    def test_missing_display_has_no_presentation_delay(self):
        trial = _carriage()
        trial["display"] = []
        result = analyze_pursuit(trial)
        self.assertEqual(result["target_source"], "physics")
        self.assertIsNone(result["disturbances"][0]["display_observation_ms"])


if __name__ == "__main__":
    unittest.main()
