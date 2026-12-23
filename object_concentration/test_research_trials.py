"""План, стимул и предъявление проб без камеры, геймпада и окна на рабочем столе."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from object_concentration.capture import CaptureAborted
from object_concentration.research_trials import _instruction_lines, plan, run_trial, stimulus_at


def meta(**extra):
    data = dict(width=1000, height=500, seed=7, time_scale=1, tracker="none", input="keyboard")
    data.update(extra)
    return data


class PlanTest(unittest.TestCase):
    def test_keyboard_instructions_do_not_ask_for_gamepad(self):
        lines = " ".join(_instruction_lines("equipment", meta(input="keyboard")))
        self.assertIn("клавиш", lines)
        self.assertNotIn("геймпад", lines)
        self.assertNotIn("стик", lines)
        pad = " ".join(_instruction_lines("equipment", meta(input="joystick")))
        self.assertIn("геймпад", pad)

    def test_order_and_durations(self):
        blocks = plan(meta())
        names = []
        for block in blocks:
            if not names or names[-1] != block["name"]:
                names.append(block["name"])
        self.assertEqual(names, [
            "equipment", "fixation_before", "pursuit", "attention",
            "posture", "voluntary_movements", "carriage", "fixation_after",
        ])
        by_name = {}
        for block in blocks:
            by_name.setdefault(block["name"], []).append(block)
        self.assertEqual([b["duration_ms"] for b in by_name["equipment"]], [20000])
        self.assertEqual([b["block_id"] for b in by_name["fixation_before"]], [1, 2, 3])
        self.assertEqual({b["duration_ms"] for b in by_name["fixation_before"]}, {20000})
        self.assertEqual(
            [(b["path"], b["frequency_hz"], b["duration_ms"]) for b in by_name["pursuit"]],
            [("horizontal", 0.2, 20000), ("horizontal", 0.4, 20000),
             ("vertical", 0.2, 20000), ("vertical", 0.4, 20000)],
        )
        self.assertEqual([b["duration_ms"] for b in by_name["attention"]], [30000, 30000])
        self.assertNotIn("rest", by_name)
        self.assertEqual(len(by_name["posture"]), 2)
        self.assertEqual(len(by_name["voluntary_movements"]), 3)
        self.assertEqual(by_name["carriage"], [blocks[-2]])
        self.assertEqual(by_name["carriage"][0]["kind"], "carriage")
        self.assertEqual([b["duration_ms"] for b in by_name["fixation_after"]], [20000])

    def test_selection_scale_and_paths(self):
        short = plan(meta(time_scale=0.1, pursuit_paths=["diagonal", "circle", "sine"]), "pursuit")
        self.assertEqual(len(short), 6)
        self.assertEqual({b["duration_ms"] for b in short}, {2000})
        self.assertEqual([b["path"] for b in short[::2]], ["diagonal", "circle", "sine"])
        self.assertEqual({b["name"] for b in plan(meta(), "fixation")},
                         {"fixation_before", "fixation_after"})
        self.assertEqual({b["name"] for b in plan(meta(), "motor")},
                         {"equipment", "posture", "voluntary_movements"})
        self.assertEqual([b["name"] for b in plan(meta(), "carriage")], ["carriage"])
        with self.assertRaises(ValueError):
            plan(meta(), "unknown")

    def test_same_plan_fields_for_demo(self):
        first = plan(meta(seed=3))
        second = plan(meta(seed=3))
        self.assertEqual(first, second)
        cue = next(b for b in first if b["kind"] == "cue")
        self.assertEqual(len(cue["cue_sequence"]), 10)
        hands = [item["hand"] for item in cue["cue_sequence"]]
        self.assertEqual(hands[0], ("left", "right", "both")[(3 + cue["block_id"] - 1) % 3])
        self.assertLessEqual(max(hands.count(h) for h in ("left", "right", "both"))
                             - min(hands.count(h) for h in ("left", "right", "both")), 1)


class StimulusTest(unittest.TestCase):
    def test_fixation_and_pursuit(self):
        spec = plan(meta(fixation_radius=14, fixation_color=(10, 20, 30),
                         fixation_position=(120, 80)), "fixation")[0]
        state = stimulus_at(spec, 0, meta(fixation_radius=14, fixation_color=(10, 20, 30),
                                          fixation_position=(120, 80)))
        self.assertEqual(state["kind"], "fixation")
        self.assertEqual((state["x"], state["y"], state["radius"]), (120.0, 80.0, 14.0))
        self.assertEqual(tuple(state["color"]), (10, 20, 30))
        self.assertNotIn("time_ms", state)

        pursuit = plan(meta(), "pursuit")[0]
        start = stimulus_at(pursuit, 0, meta())
        self.assertEqual(start["kind"], "pursuit")
        self.assertEqual(start["axis"], "x")
        self.assertAlmostEqual(start["x"], 500)
        self.assertAlmostEqual(start["y"], 250)
        quarter = stimulus_at(pursuit, 1250, meta())
        self.assertGreater(quarter["x"], start["x"])
        self.assertEqual(quarter["frequency_hz"], 0.2)

        circle = plan(meta(pursuit_paths=["circle"]), "pursuit")[0]
        point = stimulus_at(circle, 0, meta())
        self.assertAlmostEqual(point["x"], 500 + circle["amplitude_x"])
        self.assertAlmostEqual(point["y"], 250)

    def test_cue_and_shape_index(self):
        cue = next(b for b in plan(meta(), "motor") if b["kind"] == "cue")
        first = stimulus_at(cue, 0, meta())
        second = stimulus_at(cue, 2000, meta())
        self.assertEqual(first["index"], 0)
        self.assertEqual(second["index"], 1)
        self.assertEqual(first["hand"], cue["cue_sequence"][0]["hand"])
        self.assertEqual((first["dx"], first["dy"]),
                         (cue["cue_sequence"][0]["dx"], cue["cue_sequence"][0]["dy"]))
        shape = plan(meta(), "attention")[0]
        shown = stimulus_at(shape, 750, meta())
        self.assertEqual(shown["index"], 1)
        self.assertEqual(shown["shape"], shape["shape_sequence"][1])
        self.assertIn(shown["shape"], ("circle", "square", "triangle"))


class LiveTrialTest(unittest.TestCase):
    def setUp(self):
        self.pg = __import__("pygame")
        self.now = 0
        self.script = []

    def tick(self, hz):
        self.now += round(1e9 / max(hz, 1))

    def events(self):
        if self.now > 30_000_000_000:
            self.fail("проба не завершилась")
        ready = [item for item in self.script if item[0] <= self.now]
        self.script = [item for item in self.script if item[0] > self.now]
        return [item[1] for item in ready]

    def key(self, code):
        return self.pg.event.Event(self.pg.KEYDOWN, key=code)

    def run_specs(self, specs, controls=None, eyes=None, scale=0.01):
        rows = []
        surface = self.pg.display.set_mode((320, 200))
        live = SimpleNamespace(surface=surface, eyes=eyes, controls=controls,
                               clock=Mock(tick=self.tick))
        with patch.dict(os.environ, SDL_VIDEODRIVER="dummy"), \
                patch("object_concentration.research_trials.perf_counter_ns", side_effect=lambda: self.now), \
                patch.object(self.pg.event, "get", side_effect=self.events):
            self.pg.display.init()
            self.pg.font.init()
            run_trial(live, specs, meta(width=320, height=200, time_scale=scale), 
                      lambda stream, row: rows.append((stream, row)))
        return rows

    def answer_keys(self, start_ns, text):
        keys = []
        at = start_ns
        for char in text:
            keys.append((at, self.key(self.pg.K_0 + int(char))))
            at += 1_000_000
        keys.append((at, self.key(self.pg.K_RETURN)))
        return keys

    def test_rest_records_display_time_without_sensors(self):
        self.script = [(0, self.key(self.pg.K_SPACE))]
        # Короткий блок, затем ответ исследователя не нужен; самооценка и пробелы.
        rest = [dict(name="rest", block_id=1, duration_ms=200, kind="rest",
                     title="Отдых", record_input=False)]
        controls = Mock()
        controls.raw_events.side_effect = AssertionError("rest не опрашивает датчики")
        # Инструкция, 3 отсчёта, блок, перерыв, самооценка.
        self.script = [
            (0, self.key(self.pg.K_SPACE)),
            (8_000_000_000, self.key(self.pg.K_SPACE)),
        ]
        # Самооценка появится после перерыва: цифру ставим с запасом по времени скрипта.
        rows_holder = []

        def driver():
            return self.events()

        surface_rows = self._drive_rest(rest, controls)
        rows_holder.extend(surface_rows)
        streams = {stream for stream, _ in rows_holder}
        self.assertNotIn("raw", streams)
        self.assertNotIn("controls", streams)
        stimulus = [row for stream, row in rows_holder if stream == "stimulus"]
        self.assertTrue(stimulus)
        self.assertEqual(stimulus[0]["kind"], "rest")
        self.assertGreaterEqual(stimulus[0]["time_ms"], 0)
        events = [row["event"] for stream, row in rows_holder if stream == "events"]
        self.assertIn("block_start", events)
        self.assertIn("block_end", events)
        self.assertIn("rating", events)
        controls.handle.assert_not_called()

    def _drive_rest(self, rest, controls):
        pending = {"rating": False, "continued": False}

        def events():
            if self.now > 20_000_000_000:
                self.fail("rest не завершился")
            if self.now == 0:
                return [self.key(self.pg.K_SPACE)]
            # После блока ждём экран перерыва и самооценку. Время идёт тиками по ~33 мс.
            if self.now >= 4_000_000_000 and not pending["continued"]:
                pending["continued"] = True
                return [self.key(self.pg.K_SPACE)]
            if self.now >= 4_200_000_000 and not pending["rating"]:
                pending["rating"] = True
                return [self.key(self.pg.K_4), self.key(self.pg.K_RETURN)]
            return []

        rows = []
        self.pg.display.init()
        self.pg.font.init()
        surface = self.pg.display.set_mode((320, 200))
        live = SimpleNamespace(surface=surface, eyes=None, controls=controls, clock=Mock(tick=self.tick))
        with patch.dict(os.environ, SDL_VIDEODRIVER="dummy"), \
                patch("object_concentration.research_trials.perf_counter_ns", side_effect=lambda: self.now), \
                patch.object(self.pg.event, "get", side_effect=events):
            run_trial(live, rest, meta(width=320, height=200, time_scale=0.01),
                      lambda stream, row: rows.append((stream, row)))
        self.pg.display.quit()
        return rows

    def test_escape_and_raw_before_handle(self):
        order = []
        controls = Mock()
        controls.raw_events.side_effect = lambda event: order.append("raw") or []
        controls.handle.side_effect = lambda event: order.append("handle") or []
        controls.reset = Mock()
        spec = plan(meta(time_scale=0.05), "motor")
        posture = [b for b in spec if b["name"] == "posture"][:1]

        def events():
            if self.now == 0:
                return [self.key(self.pg.K_SPACE)]
            if 3_500_000_000 <= self.now < 3_600_000_000:
                return [self.pg.event.Event(self.pg.KEYDOWN, key=self.pg.K_a)]
            if self.now >= 3_600_000_000:
                return [self.key(self.pg.K_ESCAPE)]
            return []

        self.pg.display.init()
        self.pg.font.init()
        live = SimpleNamespace(surface=self.pg.display.set_mode((320, 200)), eyes=None,
                               controls=controls, clock=Mock(tick=self.tick))
        with patch.dict(os.environ, SDL_VIDEODRIVER="dummy"), \
                patch("object_concentration.research_trials.perf_counter_ns", side_effect=lambda: self.now), \
                patch.object(self.pg.event, "get", side_effect=events):
            with self.assertRaises(CaptureAborted):
                run_trial(live, posture, meta(width=320, height=200, time_scale=0.05),
                          lambda stream, row: None)
        self.assertEqual(order[:2], ["raw", "handle"])
        self.pg.display.quit()

    def test_late_gaze_once_and_screen_change_clears_queue(self):
        delivered = []

        class Eyes:
            def __init__(self):
                self.queue = []

            def drain(self):
                rows = self.queue
                self.queue = []
                delivered.extend(row["capture_ns"] for row in rows)
                return rows

        eyes = Eyes()
        seen_active = {"ns": None}

        def events():
            if self.now == 0:
                eyes.queue.append(dict(capture_ns=1, processed_ns=2, gaze_valid=False))
                return [self.key(self.pg.K_SPACE)]
            if seen_active["ns"] is None and self.now >= 3_200_000_000:
                seen_active["ns"] = self.now
                eyes.queue.append(dict(capture_ns=self.now, processed_ns=self.now + 5_000_000,
                                       gaze_x=10, gaze_y=12, gaze_valid=True, blink=False))
            if self.now >= 4_000_000_000 and not getattr(events, "done", False):
                # Поздний кадр того же съёма не должен записаться второй раз.
                events.done = True
                eyes.queue.append(dict(capture_ns=seen_active["ns"], processed_ns=self.now,
                                       gaze_valid=True))
                eyes.queue.append(dict(capture_ns=self.now, processed_ns=self.now, gaze_valid=False))
            if self.now >= 5_000_000_000 and not getattr(events, "continued", False):
                events.continued = True
                return [self.key(self.pg.K_SPACE)]
            if self.now >= 5_200_000_000 and not getattr(events, "rated", False):
                events.rated = True
                return [self.key(self.pg.K_1), self.key(self.pg.K_RETURN)]
            return []

        spec = [b for b in plan(meta(width=320, height=200, time_scale=0.01), "fixation")
                if b["name"] == "fixation_after"]
        rows = []
        self.pg.display.init()
        self.pg.font.init()
        live = SimpleNamespace(surface=self.pg.display.set_mode((320, 200)), eyes=eyes,
                               controls=None, clock=Mock(tick=self.tick))
        with patch.dict(os.environ, SDL_VIDEODRIVER="dummy"), \
                patch("object_concentration.research_trials.perf_counter_ns", side_effect=lambda: self.now), \
                patch.object(self.pg.event, "get", side_effect=events):
            run_trial(live, spec, meta(width=320, height=200, time_scale=0.01),
                      lambda stream, row: rows.append((stream, row)))
        gaze = [row for stream, row in rows if stream == "gaze"]
        self.assertEqual(len(gaze), 1)
        self.assertEqual(gaze[0]["gaze_x"], 10)
        self.assertEqual(gaze[0]["segment"], 1)
        self.assertIn(1, delivered)
        self.pg.display.quit()
