"""Проверки событий без окна, опроса клавиатуры и физического геймпада."""

import math
import unittest
from unittest.mock import patch

from object_concentration.exercise_input import Controls, control_row, hand_metrics

try:
    import pygame as pg
except ImportError:
    pg = None


@unittest.skipIf(pg is None, "Для событий нужен pygame-ce")
class KeyboardTests(unittest.TestCase):
    def setUp(self):
        self.controls = Controls("keyboard")
        self.addCleanup(self.controls.close)

    def key(self, key, down=True, **fields):
        event = pg.event.Event(pg.KEYDOWN if down else pg.KEYUP, key=key, **fields)
        return self.controls.handle(event)

    def test_two_hands_opposites_and_diagonals(self):
        self.assertEqual(self.key(pg.K_w), [("left", 0, -1)])
        self.assertEqual(self.key(pg.K_RIGHT), [("right", 1, 0)])
        d = 1 / math.sqrt(2)
        self.assertEqual(self.key(pg.K_a), [("left", -d, -d)])
        self.assertEqual(self.key(pg.K_DOWN), [("right", d, d)])
        self.assertEqual(self.key(pg.K_s), [("left", -1, 0)])
        self.assertEqual(self.key(pg.K_d), [("left", 0, 0)])
        self.assertEqual(self.key(pg.K_a, False), [("left", 1, 0)])
        self.assertEqual(self.key(pg.K_UP), [("right", 1, 0)])
        self.assertEqual(self.key(pg.K_LEFT), [("right", 0, 0)])
        self.assertEqual(self.key(pg.K_DOWN, False), [("right", 0, -1)])

    def test_tap_repeat_reset_and_focus(self):
        self.assertEqual(self.key(pg.K_SPACE), [])
        self.assertEqual(self.key(pg.K_d), [("left", 1, 0)])
        self.assertEqual(self.key(pg.K_d), [])
        self.assertEqual(self.key(pg.K_d, False), [("left", 0, 0)])
        self.assertEqual(self.key(pg.K_d, False), [])
        self.key(pg.K_a)
        self.controls.reset()
        self.assertEqual(self.key(pg.K_a, repeat=True), [])
        self.assertEqual(self.key(pg.K_UNKNOWN, scancode=pg.KSCAN_W), [("left", 0, -1)])
        self.key(pg.K_LEFT)
        lost = pg.event.Event(pg.WINDOWFOCUSLOST)
        self.assertEqual(self.controls.handle(lost), [("left", 0, 0), ("right", 0, 0)])
        self.assertEqual(self.controls.handle(lost), [])
        self.assertEqual(self.controls.handle(pg.event.Event(pg.QUIT)), [])
        self.assertEqual(self.key(pg.K_s), [("left", 0, 1)])


@unittest.skipIf(pg is None, "Для событий нужен pygame-ce")
class GamepadTests(unittest.TestCase):
    def setUp(self):
        self.joystick = self.enterContext(patch.object(pg, "joystick"))
        self.joystick.get_count.return_value = 1
        self.device = self.joystick.Joystick.return_value
        self.device.get_instance_id.return_value = 17
        self.device.get_numaxes.return_value = 6

    def axis(self, axis, value, device=17):
        return self.controls.handle(pg.event.Event(
            pg.JOYAXISMOTION, instance_id=device, axis=axis, value=value))

    def test_mapping_radial_deadzone_gain_and_reset(self):
        self.controls = Controls("joystick", axes=(3, 2, 4, 0), deadzone=0.25,
                                 sensitivity=1.5, invert=(True, False, False, True))
        self.addCleanup(self.controls.close)
        self.assertEqual(self.axis(3, 1, device=18), [])
        self.assertEqual(self.axis(1, 1), [])
        self.assertEqual(self.axis(3, 0.25), [])
        self.assertEqual(self.axis(3, 0.5), [("left", -0.5, 0)])
        self.assertEqual(self.axis(0, -1), [("right", 0, 1)])
        self.assertEqual(self.axis(0, -1), [])
        self.assertEqual(self.axis(3, 0), [("left", 0, 0)])
        self.assertEqual(self.axis(3, 0.20), [])
        # Обе компоненты внутри порога, но длина вектора уже выше него.
        (hand, x, y), = self.axis(2, 0.20)
        self.assertEqual(hand, "left")
        self.assertAlmostEqual(x, -y)
        self.assertAlmostEqual(math.hypot(x, y), (math.hypot(0.2, 0.2) - 0.25) * 2)
        self.axis(4, 1)
        (_, x, y), = self.axis(0, 1)
        self.assertAlmostEqual(math.hypot(x, y), 1)
        self.assertAlmostEqual(x, -y)
        self.controls.reset()
        self.assertEqual(self.axis(4, 1), [("right", 1, 0)])

    def test_unplug_by_instance_and_idempotent_close(self):
        self.controls = Controls("joystick")
        remove = lambda i: pg.event.Event(pg.JOYDEVICEREMOVED, instance_id=i)
        self.assertEqual(self.controls.handle(remove(18)), [])
        self.assertEqual(self.axis(0, 1), [("left", 1, 0)])
        self.device.quit.side_effect = pg.error("Устройство удалено")
        with self.assertRaises(RuntimeError):
            self.controls.handle(remove(17))
        with self.assertRaises(RuntimeError):
            self.axis(0, 1)
        self.controls.close()
        self.device.quit.assert_called_once()

    def test_missing_device_and_driver_errors(self):
        self.joystick.get_count.return_value = 0
        with self.assertRaises(RuntimeError):
            Controls("joystick")
        self.joystick.get_count.return_value = 1
        self.controls = Controls("joystick")
        self.joystick.get_count.side_effect = pg.error("Нет подключения")
        with self.assertRaises(RuntimeError):
            self.axis(0, 1)
        self.device.quit.assert_called_once()
        self.joystick.get_count.side_effect = None
        self.joystick.Joystick.side_effect = pg.error("Отключён во время открытия")
        with self.assertRaises(RuntimeError):
            Controls("joystick")

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            Controls("invalid")
        for options in ({"axes": ()}, {"axes": (0, 1, 2, 2)}, {"axes": (-1, 0, 1, 2)},
                        {"invert": (False,)}, {"deadzone": 1}, {"deadzone": -0.1},
                        {"sensitivity": 0}, {"sensitivity": math.inf}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Controls("joystick", **options)
        self.joystick.Joystick.assert_not_called()
        with self.assertRaises(ValueError):
            Controls("joystick", axes=(0, 1, 2, 6))
        self.device.quit.assert_called_once()


def frame(t, block=1, target=1, disturbance=0):
    return {
        "time_ms": t, "block_id": block, "object_x": 10, "object_y": 20,
        "target_x": 10 + target, "target_y": 20, "disturbance_id": disturbance,
        "disturbance_x": 0, "disturbance_y": 3 if disturbance else 0,
    }


def command(t, x, y=0, hand="left", block=1):
    return {"time_ms": t, "block_id": block, "hand": hand, "x": x, "y": y}


class HandMetricsTests(unittest.TestCase):
    def test_event_directions_and_latency(self):
        physics = frame(10, disturbance=1)
        row = control_row("right", 1, 0, (0, 0), 10.25, 11, physics)
        self.assertEqual(row, {
            "hand": "right", "x": 1, "y": 0, "input_event": "press",
            "input_received_time_ms": 10.25, "input_applied_time_ms": 11,
            "input_latency_ms": 0.75, "opposes": False, "toward_target": True,
        })
        change = control_row("right", 0, -1, (1, 0), 11, 11, physics)
        self.assertEqual(change["input_event"], "change")
        self.assertTrue(change["opposes"])
        self.assertFalse(change["toward_target"])
        release = control_row("right", 0, 0, (0, -1), 12, 12, physics)
        self.assertEqual(release["input_event"], "release")
        self.assertFalse(release["opposes"] or release["toward_target"])

    def test_taps_between_frames_and_same_timestamp(self):
        physics = [frame(0), frame(50)]
        rows = []
        previous = (0, 0)
        for t, x in [(5, 1), (5.25, 0), (8, 0.5), (9, 0), (10, 1), (10, 0)]:
            row = control_row("left", x, 0, previous, t, 50, physics[0])
            rows.append(dict(row, time_ms=t, block_id=1))
            previous = (x, 0)
        result = hand_metrics(physics, rows)["left"]
        self.assertEqual(result["activations"], 3)
        self.assertEqual(result["active_ms"], 1.25)
        self.assertAlmostEqual(result["mean_activation_ms"], 1.25 / 3)
        self.assertEqual(result["effort_ms"], 0.75)
        self.assertEqual(result["share_pct"], 100)

    def test_integrals_overlap_and_changes_in_physics(self):
        physics = [frame(0), frame(30, target=-1), frame(100, target=-1)]
        commands = [command(10, 1), command(20, -0.5, hand="right"),
                    command(40, 0.5), command(50, 0, 1, "right"),
                    command(70, 0), command(80, 0, hand="right")]
        result = hand_metrics(physics, commands)
        left, right = result["left"], result["right"]
        self.assertEqual(result["simultaneous_ms"], 50)
        self.assertEqual(result["cancellation_ms"], 30)
        self.assertEqual(left["activations"], 1)
        self.assertEqual(left["active_ms"], 60)
        self.assertEqual(left["effort_ms"], 45)
        self.assertEqual(right["effort_ms"], 45)
        self.assertEqual(right["share_pct"], 50)
        self.assertAlmostEqual(left["useful_pct"], 100 / 3)
        self.assertAlmostEqual(right["useful_pct"], 100 / 3)

    def test_only_first_new_correction_per_hand_and_disturbance(self):
        physics = [frame(0), frame(10, disturbance=1), frame(15, disturbance=1),
                   frame(40, disturbance=2), frame(60), frame(80)]
        commands = [
            command(5, 0, -1), command(11, 0, -1), command(12, 0),
            command(14, -1), command(17, 0, -1), command(18, 1),
            command(20, 1, hand="right"), command(44, 0, -1),
        ]
        result = hand_metrics(physics, commands)
        self.assertEqual(result["left"]["reaction_ms"], (7 + 4) / 2)
        self.assertEqual(result["right"]["reaction_ms"], 10)

    def test_block_boundary_same_id_and_time_no_final_release(self):
        physics = [frame(0, disturbance=1), frame(50, disturbance=1),
                   frame(50, block=2, disturbance=1), frame(90, block=2)]
        commands = [command(10, 1), command(50, 1, block=2), command(60, 0, block=2)]
        result = hand_metrics(physics, commands)
        self.assertEqual(result["left"]["activations"], 2)
        self.assertEqual(result["left"]["active_ms"], 50)
        self.assertEqual(result["left"]["reaction_ms"], 5)
        self.assertIsNone(result["right"]["reaction_ms"])

    def test_no_data_or_response(self):
        for physics in ([], [frame(1, disturbance=1)]):
            result = hand_metrics(physics, [])
            self.assertEqual(result["simultaneous_ms"], 0)
            self.assertEqual(result["cancellation_ms"], 0)
            for hand in ("left", "right"):
                self.assertIsNone(result[hand]["reaction_ms"])
                self.assertEqual(result[hand]["mean_activation_ms"], 0)
                self.assertEqual(result[hand]["share_pct"], 0)
                self.assertEqual(result[hand]["useful_pct"], 0)


if __name__ == "__main__":
    unittest.main()
