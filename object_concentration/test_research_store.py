import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from object_concentration.research_store import Store


class StoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "исследования"
        self.store = Store(self.root)

    def register(self):
        return self.store.register("А", "control", {"age": 61}, True)

    def complete(self, participant):
        path = self.store.new_visit(participant, {})
        self.store.finish(path, "completed")
        return path

    def test_flat_profile_and_minimal_export_separate_from_signals(self):
        profile = {
            "age": 46, "sex": "ж", "dominant_hand": "right", "affected_side": "left",
            "limitation": None, "disease_duration": 3.5, "severity": 2, "vision_correction": True,
            "visual_conditions": "очки", "gamepad_experience": False, "fatigue_before": 2,
            "fatigue_after": 4, "medication": "нет", "last_dose": None, "comment": "Повтор",
        }
        participant = self.store.register("А", "новая группа", profile, True)
        self.assertRegex(participant, r"^p_[0-9a-f]{32}$")
        self.assertEqual(self.store.profile(participant), {
            **profile, "study": "А", "group": "новая группа", "synthetic": False,
            "consent": True, "withdrawn": False, "excluded": False,
        })
        path = self.complete(participant)
        self.assertEqual(path.parent, self.root / "participants" / participant)
        self.assertEqual(list(path.iterdir()), [])
        reopened = Store(self.root)
        self.assertEqual(reopened.visits("А"), [{
            "participant_id": participant, "visit_id": path.name, "group": "новая группа",
            "path": path, "profile": profile, "synthetic": False,
        }])
        self.assertEqual(reopened.export_participants("А"), [{
            "participant_id": participant, "group": "новая группа", "synthetic": False,
        }])

    def test_no_implicit_consent_or_mode_conversion(self):
        for consent, synthetic in [(False, False), (1, False), ("нет", False), (False, "false")]:
            with self.subTest(consent=consent, synthetic=synthetic), self.assertRaises(ValueError):
                self.store.register("А", "control", {}, consent, synthetic)
        self.assertEqual(list((self.root / "participants").iterdir()), [])
        real = self.register()
        demo = self.store.register("А", "control", {}, False, synthetic=True)
        other = self.store.register("Б", "control", {}, True)
        for participant in [real, demo, other]:
            self.complete(participant)
        self.assertEqual(len({real, demo, other}), 3)
        for study, synthetic, expected in [("А", False, real), ("А", True, demo), ("Б", False, other)]:
            for query in (self.store.visits, self.store.export_participants):
                self.assertEqual([r["participant_id"] for r in query(study, synthetic)], [expected])
        with self.assertRaises(ValueError):
            self.store.visits("А", synthetic="false")
        for participant, synthetic in [(real, True), (demo, False)]:
            with self.assertRaises(ValueError):
                self.store.new_visit(participant, {"synthetic": synthetic})

    def test_reject_identifiers_non_scalar_and_nonfinite_fields(self):
        for profile in [
            {"name": "имя"}, {"email": ""}, {"comment": "test@example.invalid"},
            {"comment": "+7 (000) 000-00-00"}, {"comment": {"name": "имя"}},
            {"group": "pd"}, {"age": float("nan")}, {"severity": float("inf")},
        ]:
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                self.store.register("А", "pd", profile, True)
        self.assertEqual(self.store.export_participants("А"), [])

    def test_protocol_snapshot_and_repeat_visit(self):
        participant = self.register()
        protocol = {"version": "2", "equipment": {"version": "3", "device": "А"}}
        path = self.store.new_visit(participant, protocol)
        self.assertEqual(self.store.visits("А"), [])
        protocol["equipment"]["version"] = "4"
        self.store.finish(path, "completed")
        second = self.store.new_visit(participant, protocol)
        self.store.finish(second, "completed")
        self.assertNotEqual(path, second)
        self.assertEqual([v["path"] for v in self.store.visits("А")], [path, second])
        first = self.store.visit_info(path)["protocol"]
        self.assertEqual(first["protocol_version"], "2")
        self.assertEqual(first["equipment_version"], "3")
        self.assertEqual(first["equipment"]["version"], "3")
        self.assertEqual(self.store.visit_info(second)["protocol"]["equipment_version"], "4")
        self.assertNotIn("protocol_version", protocol)

    def test_protocol_must_not_carry_private_fields(self):
        participant = self.register()
        for data in ({"group": "control"}, {"equipment": {"profile": {}}},
                     {"blocks": [{"age": 61}]}, {"time_scale": float("nan")}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.store.new_visit(participant, data)
        self.assertEqual(list((self.root / "participants" / participant).iterdir()), [])

    def test_terminal_status_and_visit_exclusion(self):
        participant = self.register()
        path = self.store.new_visit(participant, {})
        for status in ("recording", "interrupted", ""):
            with self.assertRaises(ValueError):
                self.store.finish(path, status)
        with self.assertRaises(ValueError):
            self.store.exclude_visit(path)
        self.store.finish(path, "aborted", "Усталость")
        self.assertEqual(self.store.visit_info(path)["reason"], "Усталость")
        with self.assertRaises(ValueError):
            self.store.finish(path, "completed")
        second = self.complete(participant)
        self.store.exclude_visit(second, "Сбой камеры")
        self.store.exclude_visit(second, "Другая причина")
        self.assertEqual(self.store.visit_info(second)["exclusion_reason"], "Сбой камеры")
        self.assertEqual(self.store.visits("А"), [])
        third = self.complete(participant)
        self.assertEqual([v["path"] for v in self.store.visits("А")], [third])

    def test_withdrawal_or_exclusion_stops_recording_and_removes_past_visits(self):
        for action in ("withdraw", "exclude"):
            with self.subTest(action=action):
                participant = self.register()
                closed = self.complete(participant)
                current = self.store.new_visit(participant, {})
                getattr(Store(self.root), action)(participant, "Решение")
                profile = self.store.profile(participant)
                self.assertEqual(profile["consent"], action != "withdraw")
                self.assertEqual(profile["excluded"], action == "exclude")
                self.assertEqual(profile["withdrawn"], action == "withdraw")
                self.assertEqual(self.store.visit_info(closed)["status"], "completed")
                self.assertEqual(self.store.visit_info(current)["status"], "aborted")
                with self.assertRaises(ValueError):
                    self.store.finish(current, "completed")
                with self.assertRaises(ValueError):
                    self.store.new_visit(participant, {})
                self.assertEqual(self.store.visits("А"), [])
                self.assertEqual(self.store.export_participants("А"), [])

    def test_unknown_and_foreign_paths_cannot_affect_visit(self):
        participant = self.register()
        other = self.register()
        path = self.store.new_visit(participant, {})
        for value in ("../", "p_" + uuid4().hex, str(path), participant + "/.."):
            with self.assertRaises(ValueError):
                self.store.new_visit(value, {})
        for foreign in (self.root / participant / path.name, path.parent.parent / other / path.name,
                        path / ".." / path.name, path / "trials"):
            with self.assertRaises(ValueError):
                self.store.finish(foreign, "completed")
        self.assertEqual(self.store.visit_info(path)["status"], "recording")

    def test_directory_link_rejected(self):
        participant = self.register()
        path = self.complete(participant)
        moved = path.rename(self.root / "вне-визита")
        if os.name == "nt":
            # В Windows для junction не требуется право создания символических ссылок.
            import _winapi
            _winapi.CreateJunction(str(moved), str(path))
        else:
            path.symlink_to(moved, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.store.visits("А")
        with self.assertRaises(ValueError):
            self.store.exclude_visit(path)

    def test_existing_directory_is_never_reused_and_insert_rolls_back(self):
        participant = self.register()
        collision = uuid4()
        path = self.root / "participants" / participant / ("v_" + collision.hex)
        path.mkdir()
        marker = path / "данные"
        marker.touch()
        with patch("object_concentration.research_store.uuid4", return_value=collision):
            with self.assertRaises(FileExistsError):
                self.store.new_visit(participant, {})
        self.assertTrue(marker.exists())
        with self.assertRaises(ValueError):
            self.store.visit_info(path)

    def test_commit_failure_removes_only_reserved_directory(self):
        participant = self.register()
        saved = self.complete(participant)
        db = sqlite3.connect(self.root / "registry.sqlite3")

        def deny_commit(action, name, *_):
            if action == sqlite3.SQLITE_TRANSACTION and name == "COMMIT":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(deny_commit)
        with patch("object_concentration.research_store.sqlite3.connect", return_value=db):
            with self.assertRaises(sqlite3.DatabaseError):
                self.store.new_visit(participant, {})
        self.assertEqual(list(saved.parent.iterdir()), [saved])
        self.assertEqual(self.store.visit_info(saved)["status"], "completed")

    def test_concurrent_closures_only_one_wins(self):
        path = self.store.new_visit(self.register(), {})

        def finish(status):
            try:
                self.store.finish(path, status)
            except ValueError:
                return None
            return status

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(finish, ("completed", "aborted")))
        self.assertEqual([r for r in results if r], [self.store.visit_info(path)["status"]])

    def test_future_schema_is_not_overwritten(self):
        with closing(sqlite3.connect(self.root / "registry.sqlite3")) as db:
            db.execute("PRAGMA user_version = 999")
            with self.assertRaises(ValueError):
                Store(self.root)
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 999)


if __name__ == "__main__":
    unittest.main()
