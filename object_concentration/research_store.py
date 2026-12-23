"""Локальный реестр координатора: участники, согласие и состояние визитов.

Группа и анкета остаются в SQLite, не в каталогах сигналов. Эти каталоги
заполняет координатор. Права на корень и резервные копии задаёт оператор ОС:
псевдонимы не заменяют шифрование и разграничение доступа. В свободный текст
нельзя вводить имена, контакты или номера документов.
"""

import json
import re
import sqlite3
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from uuid import uuid4


PROFILE_FIELDS = (
    "age", "sex", "dominant_hand", "affected_side", "limitation", "disease_duration",
    "severity", "vision_correction", "visual_conditions", "gamepad_experience",
    "fatigue_before", "fatigue_after", "medication", "last_dose", "comment",
)
_PRIVATE_FIELDS = frozenset(PROFILE_FIELDS) | {
    "profile", "group", "group_label", "diagnosis", "consent", "full_name", "email", "phone",
}
_SCHEMA_VERSION = 1
_PARTICIPANTS = """
    CREATE TABLE participants (
        participant_id TEXT PRIMARY KEY NOT NULL,
        study TEXT NOT NULL,
        group_label TEXT NOT NULL,
        profile TEXT NOT NULL,
        synthetic INTEGER NOT NULL CHECK (synthetic IN (0,1)),
        consent INTEGER NOT NULL CHECK (consent IN (0,1)),
        registered_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        withdrawn_at TEXT,
        withdrawal_reason TEXT,
        excluded_at TEXT,
        exclusion_reason TEXT,
        CHECK (synthetic OR consent OR withdrawn_at IS NOT NULL)
    )
"""
_VISITS = """
    CREATE TABLE visits (
        visit_id TEXT PRIMARY KEY NOT NULL,
        participant_id TEXT NOT NULL REFERENCES participants,
        protocol TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'recording'
            CHECK (status IN ('recording','completed','aborted')),
        started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        finished_at TEXT,
        reason TEXT NOT NULL DEFAULT '',
        excluded_at TEXT,
        exclusion_reason TEXT
    )
"""
_ELIGIBLE = """
    withdrawn_at IS NULL AND excluded_at IS NULL AND (synthetic OR consent)
"""


def _flag(value: bool) -> bool:
    if type(value) is not bool:
        raise ValueError("Ожидается логическое значение")
    return value


def _text(value: str, *, optional=False) -> str:
    if not isinstance(value, str) or "\0" in value or (not optional and not value.strip()):
        raise ValueError("Некорректный текст")
    if "@" in value or re.search(r"\d(?:[ ()-]*\d){9,}", value):
        raise ValueError("Не указывайте контакты и личные номера")
    return value.strip()


def _json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def _profile_json(profile: dict) -> str:
    if not isinstance(profile, dict) or profile.keys() - set(PROFILE_FIELDS):
        raise ValueError("Разрешены только обезличенные поля анкеты")
    for value in profile.values():
        if isinstance(value, str):
            _text(value, optional=True)
        elif value is not None and type(value) not in (bool, int, float):
            raise ValueError("Поля анкеты должны содержать простые значения")
    return _json(profile)


def _check_protocol(value) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or key.casefold() in _PRIVATE_FIELDS:
                raise ValueError("В протоколе допустимы только технические параметры")
            _check_protocol(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_protocol(item)


def _protocol_json(protocol: dict, synthetic: bool) -> str:
    if not isinstance(protocol, dict) or protocol.get("synthetic", synthetic) is not synthetic:
        raise ValueError("Некорректный протокол или режим исследования")
    equipment = protocol.get("equipment", {})
    if not isinstance(equipment, dict):
        raise ValueError("Оборудование задаётся словарём")
    # Версия контракта по умолчанию; неизвестную версию устройства не придумываем.
    snapshot = dict(protocol)
    snapshot.setdefault("protocol_version", protocol.get("version", "1.0"))
    snapshot.setdefault("equipment_version", equipment.get("version"))
    _check_protocol(snapshot)
    return _json(snapshot)


def _no_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError("Ссылки и точки соединения внутри реестра запрещены")


class Store:
    """Реестр одного локального корня. Каждая операция использует своё соединение."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._participants = self.root / "participants"
        self._participants.mkdir(mode=0o700, exist_ok=True)
        self._database = self.root / "registry.sqlite3"
        with self._db(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.execute(_PARTICIPANTS)
                db.execute(_VISITS)
                db.execute("CREATE INDEX cohort ON participants(study, synthetic)")
                db.execute("CREATE INDEX history ON visits(participant_id)")
                db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            elif version != _SCHEMA_VERSION:
                raise ValueError(f"Неподдерживаемая версия реестра: {version}")
            db.execute("""CREATE TABLE IF NOT EXISTS trial_exclusions (
                visit_id TEXT NOT NULL REFERENCES visits(visit_id), trial TEXT NOT NULL,
                reason TEXT NOT NULL, excluded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(visit_id,trial))""")

    @contextmanager
    def _db(self, *, write=False):
        _no_link(self.root)
        _no_link(self._participants)
        for suffix in ("", "-journal", "-wal", "-shm"):
            _no_link(self._database.with_name(self._database.name + suffix))
        with closing(sqlite3.connect(self._database)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _participant(db, participant_id: str) -> sqlite3.Row:
        if not isinstance(participant_id, str) or not re.fullmatch(r"p_[0-9a-f]{32}", participant_id):
            raise ValueError("Некорректный код участника")
        row = db.execute(f"SELECT *, ({_ELIGIBLE}) AS eligible FROM participants WHERE participant_id=?",
                         (participant_id,)).fetchone()
        if row is None:
            raise ValueError("Участник не зарегистрирован")
        return row

    def register(self, study: str, group: str, profile: dict, consent: bool,
                 synthetic: bool = False) -> str:
        """Регистрирует участника без прямых идентификаторов и выдаёт случайный код."""
        synthetic = _flag(synthetic)
        if not _flag(consent) and not synthetic:
            raise ValueError("Для участия необходимо согласие")
        participant_id = "p_" + uuid4().hex
        directory = self._participants / participant_id
        with ExitStack() as rollback:
            with self._db(write=True) as db:
                db.execute("""
                    INSERT INTO participants(participant_id, study, group_label, profile, consent, synthetic)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (participant_id, _text(study), _text(group), _profile_json(profile), consent, synthetic))
                directory.mkdir(mode=0o700)
                rollback.callback(directory.rmdir)
            rollback.pop_all()
        return participant_id

    def profile(self, participant_id: str) -> dict:
        """Анкета координатора с полями допуска. Не передавать в метаданные проб."""
        with self._db() as db:
            row = self._participant(db, participant_id)
            return {
                **json.loads(row["profile"]), "study": row["study"], "group": row["group_label"],
                "synthetic": bool(row["synthetic"]), "consent": bool(row["consent"]),
                "withdrawn": row["withdrawn_at"] is not None, "excluded": row["excluded_at"] is not None,
            }

    def new_visit(self, participant_id: str, protocol: dict) -> Path:
        """Фиксирует неизменяемую копию протокола и резервирует новый каталог."""
        with ExitStack() as rollback:
            with self._db(write=True) as db:
                row = self._participant(db, participant_id)
                if not row["eligible"]:
                    raise ValueError("Участник не допущен к исследованию")
                snapshot = _protocol_json(protocol, bool(row["synthetic"]))
                visit_id = "v_" + uuid4().hex
                path = self._participants / participant_id / visit_id
                _no_link(path.parent)
                db.execute("INSERT INTO visits(visit_id, participant_id, protocol) VALUES (?, ?, ?)",
                           (visit_id, participant_id, snapshot))
                path.mkdir(mode=0o700)
                rollback.callback(path.rmdir)
            rollback.pop_all()
        return path

    def _visit(self, db, path: Path) -> sqlite3.Row:
        path = Path(path).absolute()
        self._check_directory(path)
        row = db.execute("SELECT * FROM visits WHERE participant_id=? AND visit_id=?",
                         (path.parent.name, path.name)).fetchone()
        if row is None:
            raise ValueError("Визит не зарегистрирован")
        return row

    def _check_directory(self, path: Path) -> None:
        if (path.parent.parent != self._participants
                or not re.fullmatch(r"p_[0-9a-f]{32}", path.parent.name)
                or not re.fullmatch(r"v_[0-9a-f]{32}", path.name)):
            raise ValueError("Некорректный путь визита")
        _no_link(path.parent)
        _no_link(path)
        if not path.is_dir():
            raise ValueError("Каталог визита не найден")

    def visit_info(self, path: Path) -> dict:
        """Состояние и снимок протокола в реестре, без группы и анкеты."""
        with self._db() as db:
            info = dict(self._visit(db, path))
            info["protocol"] = json.loads(info["protocol"])
            return info

    def finish(self, path: Path, status: str, reason: str = "") -> None:
        """Однократный переход recording → completed либо aborted."""
        if status not in ("completed", "aborted"):
            raise ValueError("Допустимы только completed и aborted")
        with self._db(write=True) as db:
            row = self._visit(db, path)
            if row["status"] != "recording":
                raise ValueError("Визит уже закрыт")
            db.execute("UPDATE visits SET status=?, reason=?, finished_at=CURRENT_TIMESTAMP WHERE visit_id=?",
                       (status, _text(reason, optional=True), row["visit_id"]))

    def _stop(self, participant_id: str, reason: str, *, withdraw: bool) -> None:
        reason = _text(reason, optional=True)
        with self._db(write=True) as db:
            row = self._participant(db, participant_id)
            if withdraw:
                if row["withdrawn_at"]:
                    return
                db.execute("""
                    UPDATE participants SET consent=0, withdrawn_at=CURRENT_TIMESTAMP, withdrawal_reason=?
                    WHERE participant_id=?
                """, (reason, participant_id))
            else:
                if row["excluded_at"]:
                    return
                db.execute("""
                    UPDATE participants SET excluded_at=CURRENT_TIMESTAMP, exclusion_reason=?
                    WHERE participant_id=?
                """, (reason, participant_id))
            db.execute("""
                UPDATE visits SET status='aborted', reason=?, finished_at=CURRENT_TIMESTAMP
                WHERE participant_id=? AND status='recording'
            """, (reason or ("Отзыв согласия" if withdraw else "Исключение участника"), participant_id))

    def withdraw(self, participant_id: str, reason: str = "") -> None:
        """Отзыв согласия: прервать запись и убрать все визиты из будущих выборок."""
        self._stop(participant_id, reason, withdraw=True)

    def exclude(self, participant_id: str, reason: str = "") -> None:
        """Исключить участника из исследования, не меняя факта согласия."""
        self._stop(participant_id, reason, withdraw=False)

    def exclude_visit(self, path: Path, reason: str = "") -> None:
        """Исключить отдельный закрытый визит, не запрещая повторный."""
        with self._db(write=True) as db:
            row = self._visit(db, path)
            if row["status"] == "recording":
                raise ValueError("Сначала завершите или прервите визит")
            db.execute("""
                UPDATE visits SET excluded_at=CURRENT_TIMESTAMP, exclusion_reason=?
                WHERE visit_id=? AND excluded_at IS NULL
            """, (_text(reason, optional=True), row["visit_id"]))

    def exclude_trial(self, path: Path, trial: str, reason: str) -> None:
        """Причина остаётся в реестре; исходные данные и слепой расчёт не меняются."""
        from .research_trials import _TRIALS
        with self._db(write=True) as db:
            row = self._visit(db, path)
            if row["status"] == "recording" or trial not in _TRIALS or not (path / "trials" / trial).is_dir():
                raise ValueError("Укажите записанную пробу закрытого визита")
            db.execute("INSERT OR IGNORE INTO trial_exclusions(visit_id, trial, reason) VALUES (?, ?, ?)",
                       (row["visit_id"], trial, _text(reason)))

    def excluded_trials(self, path: Path) -> set[str]:
        with self._db() as db:
            visit = self._visit(db, path)
            return {row["trial"] for row in db.execute(
                "SELECT trial FROM trial_exclusions WHERE visit_id=?", (visit["visit_id"],))}

    def visits(self, study: str, synthetic: bool = False) -> list[dict]:
        """Только для координатора сравнения: присоединяет группу и анкету к путям."""
        with self._db() as db:
            rows = db.execute(f"""
                SELECT participant_id, visit_id, group_label, profile, synthetic
                FROM (SELECT * FROM participants WHERE {_ELIGIBLE}) JOIN visits USING(participant_id)
                WHERE study=? AND synthetic=? AND status='completed' AND visits.excluded_at IS NULL
                ORDER BY visits.rowid
            """, (_text(study), _flag(synthetic)))
            result = []
            for row in rows:
                path = self._participants / row["participant_id"] / row["visit_id"]
                self._check_directory(path)
                result.append({
                    "participant_id": row["participant_id"], "visit_id": row["visit_id"],
                    "group": row["group_label"], "path": path, "synthetic": bool(row["synthetic"]),
                    "profile": json.loads(row["profile"]),
                })
            return result

    def export_participants(self, study: str, synthetic: bool = False) -> list[dict]:
        """Строки для экспорта допущенных участников без анкеты, причин и путей."""
        with self._db() as db:
            rows = db.execute(f"""
                SELECT participant_id, group_label, synthetic FROM participants
                WHERE study=? AND synthetic=? AND {_ELIGIBLE} ORDER BY rowid
            """, (_text(study), _flag(synthetic)))
            return [{"participant_id": row["participant_id"], "group": row["group_label"],
                     "synthetic": bool(row["synthetic"])} for row in rows]
