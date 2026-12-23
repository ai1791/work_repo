"""Проверки упражнения на поверхностях в памяти, без открытия окна и устройств."""

import math
import unittest

import pygame

from object_concentration.exercise_field import Field, panel


DT = 1 / 120
REST = (0, 0)


class FieldTests(unittest.TestCase):
    def test_start_and_contract(self):
        for width, height in [(100, 50), (320, 180), (1001, 451), (1920, 1080), (540, 960)]:
            with self.subTest(size=(width, height)):
                field = Field(width, height, 13)
                g = field.geometry
                self.assertEqual(set(g), {
                    "target_x", "target_y", "gap_width", "gap_height",
                    "object_width", "object_height", "bar_height",
                })
                self.assertGreater(g["gap_width"], g["object_width"])
                self.assertGreater(g["gap_height"], g["object_height"])
                self.assertEqual(field.snapshot(False), {
                    "object_x": g["target_x"], "object_y": g["target_y"],
                    "target_x": g["target_x"], "target_y": g["target_y"],
                    "velocity_x": 0, "velocity_y": 0, "disturbance_x": 0, "disturbance_y": 0,
                    "distance_to_target": 0, "object_inside": True, "highlight_active": False,
                    "disturbance_id": 0,
                })
                self.assertTrue(field.snapshot(True)["highlight_active"])

    def test_exact_fit_and_fractional_overhang(self):
        field = Field(1000, 450, 5)
        g = field.geometry
        dx = (g["gap_width"] - g["object_width"]) / 2
        dy = (g["gap_height"] - g["object_height"]) / 2
        # Сдвиг меньше пикселя: расчёт не должен зависеть от округления при отрисовке.
        for sx in (-1, 1):
            for sy in (-1, 1):
                field._x = g["target_x"] + sx * dx
                field._y = g["target_y"] + sy * dy
                self.assertTrue(field.snapshot(True)["highlight_active"])
                self.assertEqual(field.snapshot(True)["distance_to_target"], math.hypot(dx, dy))
                field._x += sx * 0.01
                self.assertFalse(field.snapshot(True)["object_inside"])
                field._x = g["target_x"]
                field._y += sy * 0.01
                self.assertFalse(field.snapshot(True)["highlight_active"])

    def test_hand_sum_inertia_and_no_return(self):
        one, both = (Field(1000, 450, 7, strength=0) for _ in range(2))
        initial = one.snapshot(False)
        for _ in range(120):
            one.step(DT, (0.6, -0.8), (-0.6, 0.8))
        self.assertEqual(one.snapshot(False), initial)
        for _ in range(12):
            one.step(DT, REST, (1, 0))
            both.step(DT, (1, 0), (1, 0))
        release = one.snapshot(False)
        self.assertAlmostEqual(both.snapshot(False)["velocity_x"], 2 * release["velocity_x"])
        one.step(DT, REST, REST)
        self.assertGreater(one.snapshot(False)["object_x"], release["object_x"])
        self.assertLess(one.snapshot(False)["velocity_x"], release["velocity_x"])
        for _ in range(1200):
            one.step(DT, REST, REST)
        stopped = one.snapshot(True)
        self.assertAlmostEqual(stopped["velocity_x"], 0)
        self.assertGreater(stopped["object_x"], release["object_x"])
        self.assertFalse(stopped["object_inside"])
        self.assertEqual(stopped["disturbance_id"], 0)

    def test_speed_limit_and_edges(self):
        field = Field(1000, 450, 2, strength=0)
        g = field.geometry
        for sign in (1, -1):
            direction = (sign * 0.8, sign * 0.6)
            peak = 0
            for _ in range(600):
                field.step(DT, direction, direction)
                state = field.snapshot(False)
                peak = max(peak, math.hypot(state["velocity_x"], state["velocity_y"]))
                self.assertLessEqual(abs(state["object_x"] - 500), (1000 - g["object_width"]) / 2)
                self.assertLessEqual(abs(state["object_y"] - 225), (450 - g["object_height"]) / 2)
            self.assertAlmostEqual(peak, 380)
            self.assertEqual((state["velocity_x"], state["velocity_y"]), REST)
            self.assertEqual(state["object_x"], 500 + sign * (499 - g["object_width"] / 2))
            self.assertEqual(state["object_y"], 225 + sign * (224 - g["object_height"] / 2))

    def test_seeded_smooth_pulses(self):
        def run(seed):
            field = Field(800, 600, seed, strength=300, interval=0.25, duration=0.5)
            samples = []
            for _ in range(480):
                field.step(DT, REST, REST)
                s = field.snapshot(False)
                samples.append((s["disturbance_id"], s["disturbance_x"], s["disturbance_y"]))
            return samples

        samples = run(19)
        self.assertEqual(samples, run(19))
        self.assertNotEqual(samples, run(20))
        pulses = {}
        previous = REST
        for number, x, y in samples:
            self.assertLessEqual(math.dist((x, y), previous), 300 * math.pi * DT / 0.5)
            previous = x, y
            if number:
                pulses.setdefault(number, []).append((x, y))
            else:
                self.assertEqual((x, y), REST)
        self.assertGreaterEqual(len(pulses), 4)
        self.assertEqual(list(pulses), list(range(1, len(pulses) + 1)))
        self.assertNotEqual(math.atan2(*pulses[1][0]), math.atan2(*pulses[2][0]))
        for pulse in list(pulses.values())[:-1]:
            self.assertEqual(len(pulse), 60)
            self.assertAlmostEqual(max(math.hypot(x, y) for x, y in pulse), 300, delta=0.25)

    def test_parameters_and_zero_step(self):
        easy, normal, hard = [Field(1000, 450, 2, level) for level in ("easy", "normal", "hard")]
        self.assertTrue(easy.strength < normal.strength < hard.strength)
        self.assertTrue(easy.interval > normal.interval > hard.interval)
        for kwargs in [{"difficulty": "x"}, {"strength": -1}, {"interval": 0}, {"duration": math.nan}]:
            with self.assertRaises(ValueError):
                Field(1000, 450, 0, **kwargs)
        with self.assertRaises(ValueError):
            Field(99, 50, 2)
        start = normal.snapshot(False)
        normal.step(0, REST, (0, 1))
        for dt in (-DT, math.inf):
            with self.assertRaises(ValueError):
                normal.step(dt, REST, REST)
        self.assertEqual(normal.snapshot(False), start)


class DrawingTests(unittest.TestCase):
    def test_five_lines_and_both_bars(self):
        surface = pygame.Surface((1000, 450))
        field = Field(*surface.get_size(), 3, strength=0)
        g = field.geometry
        x, y = g["target_x"], g["target_y"]
        offset = (g["gap_height"] + g["bar_height"]) // 2
        before = field.snapshot(True)
        for feedback in (False, True):
            field.draw(surface, feedback)
            top = surface.get_at((x, y - offset))
            self.assertEqual(top, surface.get_at((x, y + offset)))
            self.assertEqual(top.g > top.r, feedback)
            blue = surface.get_at((x, y))
            self.assertGreater(blue.b, blue.g)
        self.assertEqual(before, field.snapshot(True))
        pixels = [surface.get_at((10, row)) for row in range(450)]
        lines = [p.b > p.g for p in pixels]
        self.assertEqual(sum(b and not a for a, b in zip(lines, lines[1:])), 5)
        for _ in range(60):
            field.step(DT, (1, 0), REST)
        field.draw(surface, True)
        for bar_y in (y - offset, y + offset):
            bar = surface.get_at((x, bar_y))
            self.assertGreater(bar.r, bar.g)
        with self.assertRaises(ValueError):
            field.draw(pygame.Surface((320, 180)), True)

    def test_instruction_panel(self):
        for size in [(320, 180), (1280, 720)]:
            surface = pygame.Surface(size)
            panel(surface, "Пауза", [])
            before = pygame.image.tobytes(surface, "RGB")
            panel(surface, "Тренировка", ["Удерживайте полоску в проёме. " * 4, "", "Пробел — начать"])
            self.assertNotEqual(before, pygame.image.tobytes(surface, "RGB"))
            self.assertNotEqual(surface.get_at((0, 0)), surface.get_at(surface.get_rect().center))


if __name__ == "__main__":
    unittest.main()
