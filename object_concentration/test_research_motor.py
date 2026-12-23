"""Моторный анализ: синтетические журналы и события, без окна и оборудования."""

import copy
import json
import math
import unittest
from unittest.mock import Mock, patch

from object_concentration.exercise_input import Controls
from object_concentration.research_motor import analyze_motor

try:
    import pygame as pg
except ImportError:
    pg = None


@unittest.skipIf(pg is None, "Нужен pygame-ce для создания событий")
class RawInputTests(unittest.TestCase):
    def test_joystick_before_handle(self):
        joy = self.enterContext(patch.object(pg, "joystick"))
        joy.get_count.return_value = 1
        device = joy.Joystick.return_value
        device.get_numaxes.return_value = 6
        device.get_instance_id.return_value = 17
        controls = Controls("joystick", (2, 0, 4, 3), 0.25, invert=(True, False, False, True))
        self.addCleanup(controls.close)

        def axis(i, x, device_id=17, **fields):
            return pg.event.Event(pg.JOYAXISMOTION, axis=i, value=x, instance_id=device_id, **fields)

        for event in (pg.event.Event(pg.QUIT), axis(1, 1), axis(2, 1, 18)):
            self.assertEqual(controls.raw_events(event), [])
        event = axis(2, .125, timestamp=0)
        expected = [dict(hand="left", axis="x", value=.125, raw_x=.125, raw_y=0, device_ms=0)]
        self.assertEqual(controls.raw_events(event), expected)
        self.assertEqual(controls.raw_events(event), expected)
        self.assertEqual(controls.raw_events(axis(0, 1))[0]["raw_x"], 0)
        self.assertEqual(controls.handle(event), [])
        y = axis(0, .5)
        self.assertEqual(controls.raw_events(y), [
            dict(hand="left", axis="y", value=.5, raw_x=.125, raw_y=.5, device_ms=None)])
        self.assertLess(controls.handle(y)[0][1], 0)
        self.assertEqual(controls.raw_events(axis(3, 1))[0]["hand"], "right")
        self.assertEqual(controls.handle(axis(3, 1)), [("right", 0, -1)])
        controls.reset()
        self.assertEqual(controls.raw_events(y)[0]["raw_x"], 0)
        device.get_axis.assert_not_called()

    def test_keyboard_and_external(self):
        key = pg.event.Event(pg.KEYDOWN, key=pg.K_d)
        keyboard = Controls("keyboard")
        self.addCleanup(keyboard.close)
        self.assertEqual(keyboard.raw_events(key), [])
        self.assertEqual(keyboard.handle(key), [("left", 1, 0)])
        adapter = Mock()
        adapter.raw_events.return_value = [dict(hand="right", axis="x", value=.4,
                                                raw_x=.4, raw_y=0, device_ms=123)]
        adapter.handle.return_value = [("right", .3, 0)]
        external = Controls("external", adapter=adapter)
        self.addCleanup(external.close)
        self.assertEqual(external.raw_events(key), adapter.raw_events.return_value)
        self.assertEqual(external.handle(key), [("right", .3, 0)])


def row(t, **fields):
    return dict(time_ms=t, block_id=1, **fields)


def command(t, x, y=0, hand="left", **fields):
    return row(t, x=x, y=y, hand=hand, **fields)


def cue(t, index=0, hand="left"):
    return row(t, hand=hand, index=index, kind="cue", dx=1, dy=0)


def frame(t, x, inside=False, impulse=1):
    return row(t, object_x=x, object_y=0, target_x=10, target_y=0, object_inside=inside,
               disturbance_id=impulse, disturbance_x=0, disturbance_y=2 if impulse else 0)


class MotorTests(unittest.TestCase):
    def test_hold_integrals_and_joint_activity(self):
        trial = dict(name="posture", meta={"input": "keyboard"},
                     controls=[command(10, .5), command(20, -1, hand="right"),
                               command(60, 0), command(70, 0, hand="right")],
                     stimulus=[row(0, kind="posture"), row(100, kind="posture")])
        original = copy.deepcopy(trial)
        result = analyze_motor(trial)
        self.assertEqual(trial, original)
        self.assertIn("Клавиатура", " ".join(result["notes"]))
        m = result["metrics"]
        self.assertEqual(m["left_activations"], 1)
        self.assertEqual(m["left_active_ms"], 50)
        self.assertEqual(m["left_mean_activation_ms"], 50)
        self.assertEqual(m["left_effort_ms"], 25)
        self.assertAlmostEqual(m["left_share_pct"], 100 / 3)
        self.assertEqual(m["right_effort_ms"], 50)
        self.assertEqual(m["simultaneous_ms"], 40)
        self.assertEqual(m["cancellation_ms"], 40)
        self.assertEqual(m["left_mean_magnitude"], .25)
        self.assertEqual(m["left_max_magnitude"], .5)
        self.assertEqual(m["left_std"], .25)
        self.assertAlmostEqual(m["left_rms"], math.sqrt(.125))
        self.assertIsNone(m["left_reaction_ms"])
        self.assertIsNone(m["left_raw_rms"])
        self.assertIsNone(m["left_smoothness"])
        self.assertEqual([p["time_ms"] for p in result["series"]], [0, 10, 20, 60, 70, 100])

    def test_equipment_raw_below_deadzone_invalid_and_sparse(self):
        trial = dict(name="equipment", meta={"input": "joystick"},
                     raw=[row(t, hand="left", axis="x", value=x, raw_x=x, raw_y=0)
                          for t, x in [(0, -.1), (10, 0), (20, .1), (30, math.nan), (9000, -.1)]])
        result = analyze_motor(trial)
        json.dumps(result, allow_nan=False)
        m = result["metrics"]
        self.assertEqual(m["left_active_ms"], 0)
        self.assertEqual(m["left_raw_events"], 4)
        self.assertAlmostEqual(m["left_raw_rms"], math.sqrt(.03 / 4))
        self.assertAlmostEqual(m["left_raw_path_length"], .2)
        self.assertAlmostEqual(m["left_raw_mean_speed"], 10)
        self.assertAlmostEqual(m["left_raw_mean_acceleration"], 0)
        self.assertEqual(m["left_raw_smoothness"], 1)
        self.assertIsNone(m["right_raw_mean_speed"])
        self.assertFalse(any("hz" in key for key in m))

    def test_turns_equal_times_and_segment_boundaries(self):
        trial = dict(name="posture", controls=[
            command(0, .25, segment=1), command(100, .5, segment=1),
            command(200, .25, segment=1), command(300, 1, segment=2),
            command(300, 0, segment=2), dict(command(300, 1), block_id=2)],
            events=[dict(row(350, event="block_end"), block_id=2)])
        m = analyze_motor(trial)["metrics"]
        self.assertAlmostEqual(m["left_mean_speed"], 2.5)
        self.assertAlmostEqual(m["left_max_acceleration"], 50)
        self.assertEqual(m["left_smoothness"], 0)
        self.assertEqual(m["left_path_length"], 3.75)
        self.assertEqual(m["left_turns"], 2)
        self.assertEqual(m["left_activations"], 3)
        self.assertEqual(m["left_active_ms"], 250)
        self.assertEqual(m["left_max_magnitude"], 1)

    def test_pause_and_resume_without_segment(self):
        t = dict(name="voluntary_movements", stimulus=[cue(0)],
                 controls=[command(10, -1), command(400, 1)],
                 events=[row(50, event="pause"), row(350, event="resume"), row(420, event="block_end")])
        m = analyze_motor(t)["metrics"]
        self.assertEqual(m["left_active_ms"], 60)
        self.assertEqual(m["left_activations"], 2)
        self.assertIsNone(m["left_mean_speed"])
        self.assertIsNone(m["left_reaction_ms"])

    def test_repeated_cues_second_hand_and_terminal_release(self):
        trial = dict(name="voluntary_movements",
                     stimulus=[cue(0), cue(20), cue(100, 1), cue(200, 2, "both")],
                     controls=[command(5, -1), command(10, 1, hand="right"),
                               command(25, .8, .6), command(35, .6, -.8), command(40, 1),
                               command(60, 0, hand="right"), command(110, 1),
                               command(210, 1, hand="right"), command(220, .5),
                               command(300, 0, input_event="release")],
                     events=[row(300, event="block_end")])
        result = analyze_motor(trial)
        first, second, left, right = result["events"]
        self.assertEqual(first["reaction_ms"], 25)
        self.assertAlmostEqual(first["overshoot_deg"], math.degrees(math.atan2(.8, .6)))
        self.assertEqual(first["stabilization_ms"], 40)
        self.assertEqual(first["other_active_ms"], 50)
        self.assertIsNone(second["reaction_ms"])  # Старая команда не ответ.
        self.assertEqual(left["stabilization_ms"], 20)
        self.assertEqual(right["reaction_ms"], 10)
        self.assertIsNone(right["other_active_ms"])
        self.assertEqual(result["metrics"]["left_reaction_ms"], 22.5)
        self.assertEqual(result["metrics"]["left_stimuli"], 3)
        self.assertEqual(result["metrics"]["left_responses"], 2)
        p = next(p for p in result["series"] if p["time_ms"] == 35)
        self.assertEqual(p["left_goal"], .6)
        self.assertEqual(p["left_residual"], -.8)
        self.assertIsNone(p["right_goal"])

    def test_carriage_projection_reaction_and_joint_outcome(self):
        trial = dict(name="carriage",
                     physics=[frame(0, 0, impulse=0), frame(5, 1), frame(25, 10, True),
                              frame(30, 13, impulse=0), frame(50, 9, True, 0),
                              frame(60, 10, True, 2), frame(80, 10, True, 2)],
                     controls=[command(0, 1), command(10, .6, -.8), command(15, 0, -1, "right")])
        result = analyze_motor(trial)
        first, second, *missed = result["events"]
        self.assertEqual(first["reaction_ms"], 5)
        self.assertEqual(second["reaction_ms"], 10)
        self.assertEqual(first["overshoot_px"], 3)
        self.assertEqual(first["stabilization_ms"], 45)
        self.assertTrue(all(e["reaction_ms"] is None for e in missed))
        p = next(p for p in result["series"] if p["time_ms"] == 10)
        self.assertEqual(p["left_goal"], .6)
        self.assertEqual(p["left_compensation"], .8)
        self.assertEqual(p["left_residual"], -.8)
        self.assertIsNone(result["series"][-1]["left_goal"])

    def test_invalid_command_and_empty_streams(self):
        trial = dict(name="posture", controls=[command(0, .5), command(10, math.nan),
                                                command(50, -.5), command(60, 0)])
        result = analyze_motor(trial)
        json.dumps(result, allow_nan=False)
        self.assertIsNone(result["series"][1]["left_magnitude"])
        self.assertEqual(result["metrics"]["left_active_ms"], 20)
        self.assertIsNone(result["metrics"]["left_mean_acceleration"])
        self.assertEqual(analyze_motor({"name": "rest"}), {})
        empty = analyze_motor({"name": "equipment"})
        self.assertIsNone(empty["metrics"]["right_rms"])
        self.assertIsNone(empty["metrics"]["left_share_pct"])
        self.assertEqual(empty["series"], [])


if __name__ == "__main__":
    unittest.main()
