"""
database.py — Модуль информационного обеспечения ИАД-системы детекции мошеннических транзакций.
Реализует логическую и физическую модель данных на основе SQLite3.

Курсовой проект: Интеллектуальная система детекции аномалий в банковских транзакциях
Дисциплина: Анализ и визуализация бизнес-информации
"""

import sqlite3
import os
import json
import datetime
from typing import Optional, List, Dict, Any, Tuple

# ──────────────────────────────────────────────────────────────────────────────
# 1. КОНСТАНТЫ И КОНФИГУРАЦИЯ
# ──────────────────────────────────────────────────────────────────────────────

DB_PATH = "fraud_detection.db"

# SQL-скрипты создания таблиц (DDL)
CREATE_TRANSACTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS transactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_time REAL    NOT NULL,
    amount          REAL    NOT NULL,
    features_json   TEXT    NOT NULL,  -- JSON-строка признаков V1–V28
    true_label      INTEGER,           -- NULL если метка неизвестна (online)
    created_at      TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

CREATE_PREDICTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id      INTEGER NOT NULL REFERENCES transactions(id),
    model_id            INTEGER NOT NULL REFERENCES models(id),
    predicted_label     INTEGER NOT NULL,  -- 0=норма, 1=мошенничество
    fraud_probability   REAL    NOT NULL,  -- вероятность класса 1
    is_blocked          INTEGER NOT NULL DEFAULT 0,  -- 1=транзакция заблокирована
    created_at          TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (transaction_id) REFERENCES transactions(id),
    FOREIGN KEY (model_id)       REFERENCES models(id)
);
"""

CREATE_MODELS_TABLE = """
CREATE TABLE IF NOT EXISTS models (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    NOT NULL,
    version         TEXT    NOT NULL,
    description     TEXT,
    accuracy        REAL,
    precision_score REAL,
    recall_score    REAL,
    f1_score        REAL,
    roc_auc         REAL,
    threshold       REAL    NOT NULL DEFAULT 0.5,
    is_active       INTEGER NOT NULL DEFAULT 1,  -- активная модель
    trained_at      TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    model_path      TEXT,
    tp              INTEGER DEFAULT 0,
    fp              INTEGER DEFAULT 0,
    fn              INTEGER DEFAULT 0,
    tn              INTEGER DEFAULT 0
);
"""

CREATE_ALERTS_TABLE = """
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id  INTEGER NOT NULL REFERENCES transactions(id),
    prediction_id   INTEGER NOT NULL REFERENCES predictions(id),
    alert_level     TEXT    NOT NULL CHECK(alert_level IN ('LOW','MEDIUM','HIGH','CRITICAL')),
    message         TEXT    NOT NULL,
    is_resolved     INTEGER NOT NULL DEFAULT 0,
    resolved_at     TEXT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

CREATE_AUDIT_LOG_TABLE = """
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type  TEXT    NOT NULL,
    entity_type TEXT    NOT NULL,
    entity_id   INTEGER,
    details     TEXT,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

# Индексы для ускорения запросов
CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_transactions_created ON transactions(created_at);",
    "CREATE INDEX IF NOT EXISTS idx_predictions_transaction ON predictions(transaction_id);",
    "CREATE INDEX IF NOT EXISTS idx_predictions_label ON predictions(predicted_label);",
    "CREATE INDEX IF NOT EXISTS idx_alerts_level ON alerts(alert_level);",
    "CREATE INDEX IF NOT EXISTS idx_alerts_resolved ON alerts(is_resolved);",
]


# ──────────────────────────────────────────────────────────────────────────────
# 2. КЛАСС УПРАВЛЕНИЯ БАЗОЙ ДАННЫХ
# ──────────────────────────────────────────────────────────────────────────────

class FraudDatabase:
    """
    Класс обеспечивает полный цикл работы с базой данных ИАД-системы:
    - инициализацию и создание схемы БД;
    - операции CRUD для всех сущностей;
    - вспомогательные аналитические запросы.
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.conn: Optional[sqlite3.Connection] = None

    # ── Подключение ──────────────────────────────────────────────────────────

    def connect(self):
        """Открыть соединение с БД, включить поддержку внешних ключей."""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row          # строки возвращаются как dict
        self.conn.execute("PRAGMA foreign_keys = ON;")
        return self

    def close(self):
        """Корректно закрыть соединение."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.conn.rollback()
        else:
            self.conn.commit()
        self.close()

    # ── Инициализация схемы ───────────────────────────────────────────────────

    def initialize_schema(self):
        """Создать все таблицы и индексы, если они ещё не существуют."""
        cursor = self.conn.cursor()
        for ddl in [
            CREATE_MODELS_TABLE,        # models должна создаваться первой (FK)
            CREATE_TRANSACTIONS_TABLE,
            CREATE_PREDICTIONS_TABLE,
            CREATE_ALERTS_TABLE,
            CREATE_AUDIT_LOG_TABLE,
        ]:
            cursor.execute(ddl)
        for idx_sql in CREATE_INDEXES:
            cursor.execute(idx_sql)
        # Добавить новые колонки в существующие БД (если их ещё нет)
        for col in ["tp", "fp", "fn", "tn"]:
            try:
                cursor.execute(f"ALTER TABLE models ADD COLUMN {col} INTEGER DEFAULT 0")
            except Exception:
                pass  # колонка уже существует
        self.conn.commit()
        print("[DB] Схема базы данных инициализирована.")

    # ── CRUD: transactions ────────────────────────────────────────────────────

    def insert_transaction(
        self,
        transaction_time: float,
        amount: float,
        features: Dict[str, float],
        true_label: Optional[int] = None,
    ) -> int:
        """Записать транзакцию. Возвращает id новой записи."""
        features_json = json.dumps(features)
        cursor = self.conn.cursor()
        cursor.execute(
            """INSERT INTO transactions (transaction_time, amount, features_json, true_label)
               VALUES (?, ?, ?, ?)""",
            (transaction_time, amount, features_json, true_label),
        )
        self.conn.commit()
        tx_id = cursor.lastrowid
        self._log_event("INSERT", "transactions", tx_id, f"amount={amount}")
        return tx_id

    def get_transaction(self, tx_id: int) -> Optional[Dict]:
        """Получить транзакцию по id."""
        row = self.conn.execute(
            "SELECT * FROM transactions WHERE id = ?", (tx_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_recent_transactions(self, limit: int = 20) -> List[Dict]:
        """Получить последние N транзакций."""
        rows = self.conn.execute(
            "SELECT * FROM transactions ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ── CRUD: models ──────────────────────────────────────────────────────────

    def register_model(
        self,
        name: str,
        version: str,
        description: str = "",
        metrics: Optional[Dict[str, float]] = None,
        threshold: float = 0.5,
        model_path: str = "",
    ) -> int:
        """Зарегистрировать обученную модель в реестре."""
        m = metrics or {}
        cursor = self.conn.cursor()
        # деактивировать предыдущие версии той же модели
        cursor.execute(
            "UPDATE models SET is_active = 0 WHERE name = ?", (name,)
        )
        cursor.execute(
            """INSERT INTO models
               (name, version, description, accuracy, precision_score,
                recall_score, f1_score, roc_auc, threshold, model_path,
                tp, fp, fn, tn)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                name, version, description,
                m.get("accuracy"), m.get("precision"), m.get("recall"),
                m.get("f1"), m.get("roc_auc"), threshold, model_path,
                m.get("tp", 0), m.get("fp", 0), m.get("fn", 0), m.get("tn", 0),
            ),
        )
        self.conn.commit()
        model_id = cursor.lastrowid
        self._log_event("INSERT", "models", model_id, f"name={name}, version={version}")
        return model_id

    def get_active_model(self, name: str) -> Optional[Dict]:
        """Получить активную версию модели по имени."""
        row = self.conn.execute(
            "SELECT * FROM models WHERE name = ? AND is_active = 1", (name,)
        ).fetchone()
        return dict(row) if row else None

    # ── CRUD: predictions ─────────────────────────────────────────────────────

    def save_prediction(
        self,
        transaction_id: int,
        model_id: int,
        predicted_label: int,
        fraud_probability: float,
        is_blocked: bool = False,
    ) -> int:
        """Сохранить результат предсказания."""
        cursor = self.conn.cursor()
        cursor.execute(
            """INSERT INTO predictions
               (transaction_id, model_id, predicted_label, fraud_probability, is_blocked)
               VALUES (?, ?, ?, ?, ?)""",
            (transaction_id, model_id, predicted_label,
             fraud_probability, int(is_blocked)),
        )
        self.conn.commit()
        return cursor.lastrowid

    def get_prediction_by_transaction(self, tx_id: int) -> Optional[Dict]:
        """Получить предсказание для транзакции."""
        row = self.conn.execute(
            """SELECT p.*, m.name AS model_name, m.version AS model_version
               FROM predictions p
               JOIN models m ON p.model_id = m.id
               WHERE p.transaction_id = ?
               ORDER BY p.created_at DESC LIMIT 1""",
            (tx_id,),
        ).fetchone()
        return dict(row) if row else None

    # ── CRUD: alerts ──────────────────────────────────────────────────────────

    def create_alert(
        self,
        transaction_id: int,
        prediction_id: int,
        fraud_probability: float,
        amount: float,
    ) -> int:
        """Создать предупреждение на основе вероятности мошенничества."""
        level, message = self._determine_alert(fraud_probability, amount)
        cursor = self.conn.cursor()
        cursor.execute(
            """INSERT INTO alerts
               (transaction_id, prediction_id, alert_level, message)
               VALUES (?, ?, ?, ?)""",
            (transaction_id, prediction_id, level, message),
        )
        self.conn.commit()
        alert_id = cursor.lastrowid
        self._log_event("INSERT", "alerts", alert_id, f"level={level}")
        return alert_id

    @staticmethod
    def _determine_alert(prob: float, amount: float) -> Tuple[str, str]:
        """Определить уровень предупреждения по вероятности и сумме."""
        if prob >= 0.90:
            return "CRITICAL", (
                f"Высоковероятное мошенничество (p={prob:.2%}). "
                f"Сумма: {amount:.2f} руб. Транзакция заблокирована автоматически."
            )
        elif prob >= 0.70:
            return "HIGH", (
                f"Подозрительная транзакция (p={prob:.2%}). "
                f"Сумма: {amount:.2f} руб. Требуется проверка службой безопасности."
            )
        elif prob >= 0.50:
            return "MEDIUM", (
                f"Аномальное поведение (p={prob:.2%}). "
                f"Сумма: {amount:.2f} руб. Рекомендуется дополнительная верификация."
            )
        else:
            return "LOW", (
                f"Незначительное отклонение (p={prob:.2%}). "
                f"Сумма: {amount:.2f} руб. Транзакция одобрена."
            )

    def get_open_alerts(self) -> List[Dict]:
        """Получить все неразрешённые предупреждения."""
        rows = self.conn.execute(
            """SELECT a.*, t.amount, t.transaction_time
               FROM alerts a
               JOIN transactions t ON a.transaction_id = t.id
               WHERE a.is_resolved = 0
               ORDER BY a.created_at DESC"""
        ).fetchall()
        return [dict(r) for r in rows]

    def resolve_alert(self, alert_id: int):
        """Отметить предупреждение как разрешённое."""
        self.conn.execute(
            "UPDATE alerts SET is_resolved=1, resolved_at=datetime('now','localtime') WHERE id=?",
            (alert_id,),
        )
        self.conn.commit()

    # ── Аналитические запросы ─────────────────────────────────────────────────

    def get_fraud_statistics(self) -> Dict[str, Any]:
        """Вернуть сводную статистику по мошенническим транзакциям."""
        row = self.conn.execute(
            """SELECT
                COUNT(*) AS total_transactions,
                SUM(CASE WHEN p.predicted_label = 1 THEN 1 ELSE 0 END) AS fraud_count,
                SUM(CASE WHEN p.predicted_label = 0 THEN 1 ELSE 0 END) AS legit_count,
                AVG(p.fraud_probability) AS avg_fraud_prob,
                SUM(CASE WHEN p.is_blocked = 1 THEN 1 ELSE 0 END) AS blocked_count
               FROM predictions p"""
        ).fetchone()
        return dict(row) if row else {}

    def get_daily_fraud_summary(self) -> List[Dict]:
        """Вернуть ежедневную сводку по мошенничеству."""
        rows = self.conn.execute(
            """SELECT
                DATE(t.created_at) AS day,
                COUNT(*) AS transactions,
                SUM(p.predicted_label) AS fraud_detected,
                ROUND(AVG(t.amount), 2) AS avg_amount
               FROM transactions t
               JOIN predictions p ON t.id = p.transaction_id
               GROUP BY DATE(t.created_at)
               ORDER BY day DESC"""
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Аудит ─────────────────────────────────────────────────────────────────

    def _log_event(self, event_type: str, entity_type: str,
                   entity_id: Optional[int] = None, details: str = ""):
        """Записать событие в журнал аудита."""
        self.conn.execute(
            """INSERT INTO audit_log (event_type, entity_type, entity_id, details)
               VALUES (?, ?, ?, ?)""",
            (event_type, entity_type, entity_id, details),
        )

    def get_audit_log(self, limit: int = 50) -> List[Dict]:
        """Получить последние записи журнала аудита."""
        rows = self.conn.execute(
            "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


# ──────────────────────────────────────────────────────────────────────────────
# 3. ТЕСТИРОВАНИЕ БАЗЫ ДАННЫХ (раздел 4.3)
# ──────────────────────────────────────────────────────────────────────────────

def run_database_tests():
    """
    Тестовые транзакции для проверки корректности работы БД.
    Соответствует подразделу 4.3 пояснительной записки.
    """
    print("=" * 60)
    print("ТЕСТИРОВАНИЕ БАЗЫ ДАННЫХ")
    print("=" * 60)

    test_db_path = "test_fraud.db"
    # удалить старый тестовый файл если есть
    if os.path.exists(test_db_path):
        os.remove(test_db_path)

    db = FraudDatabase(test_db_path)
    db.connect()
    db.initialize_schema()

    # ── Тест 1: регистрация модели ────────────────────────────────────────────
    print("\n[ТЕСТ 1] Регистрация модели в реестре...")
    model_id = db.register_model(
        name="EnsembleAntiFraud",
        version="1.0.0",
        description="Ансамблевая модель: RandomForest + IsolationForest",
        metrics={
            "accuracy": 0.9994,
            "precision": 0.9512,
            "recall": 0.8163,
            "f1": 0.8787,
            "roc_auc": 0.9801,
        },
        threshold=0.5,
        model_path="models/ensemble_v1.pkl",
    )
    print(f"  ✓ Модель зарегистрирована, id={model_id}")
    active = db.get_active_model("EnsembleAntiFraud")
    assert active is not None and active["id"] == model_id
    print(f"  ✓ Активная модель найдена: {active['name']} v{active['version']}")

    # ── Тест 2: запись нормальной транзакции ──────────────────────────────────
    print("\n[ТЕСТ 2] Добавление нормальной транзакции...")
    features_normal = {f"V{i}": round(0.1 * i, 4) for i in range(1, 29)}
    tx1_id = db.insert_transaction(
        transaction_time=0.0,
        amount=89.50,
        features=features_normal,
        true_label=0,
    )
    print(f"  ✓ Транзакция добавлена, id={tx1_id}")

    pred1_id = db.save_prediction(
        transaction_id=tx1_id,
        model_id=model_id,
        predicted_label=0,
        fraud_probability=0.02,
        is_blocked=False,
    )
    print(f"  ✓ Предсказание сохранено, id={pred1_id}, label=0, prob=0.02")

    # ── Тест 3: запись мошеннической транзакции ───────────────────────────────
    print("\n[ТЕСТ 3] Добавление подозрительной транзакции...")
    features_fraud = {f"V{i}": round(-2.5 * i + 0.3, 4) for i in range(1, 29)}
    tx2_id = db.insert_transaction(
        transaction_time=3600.0,
        amount=2500.00,
        features=features_fraud,
        true_label=1,
    )
    pred2_id = db.save_prediction(
        transaction_id=tx2_id,
        model_id=model_id,
        predicted_label=1,
        fraud_probability=0.93,
        is_blocked=True,
    )
    alert_id = db.create_alert(tx2_id, pred2_id, 0.93, 2500.00)
    print(f"  ✓ Мошенническая транзакция записана, id={tx2_id}")
    print(f"  ✓ Предсказание: label=1, prob=0.93, blocked=True")
    print(f"  ✓ Предупреждение создано, id={alert_id}")

    # ── Тест 4: чтение и проверка данных ─────────────────────────────────────
    print("\n[ТЕСТ 4] Проверка целостности данных...")
    tx = db.get_transaction(tx1_id)
    assert tx is not None and tx["amount"] == 89.50
    print(f"  ✓ Транзакция #{tx1_id}: amount={tx['amount']}, label={tx['true_label']}")

    pred = db.get_prediction_by_transaction(tx2_id)
    assert pred is not None and pred["predicted_label"] == 1
    print(f"  ✓ Предсказание для транзакции #{tx2_id}: label={pred['predicted_label']}")

    # ── Тест 5: открытые предупреждения ──────────────────────────────────────
    print("\n[ТЕСТ 5] Работа с предупреждениями...")
    open_alerts = db.get_open_alerts()
    assert len(open_alerts) == 1
    print(f"  ✓ Открытых предупреждений: {len(open_alerts)}")
    print(f"  ✓ Уровень: {open_alerts[0]['alert_level']}")

    db.resolve_alert(alert_id)
    open_alerts = db.get_open_alerts()
    assert len(open_alerts) == 0
    print(f"  ✓ После разрешения открытых предупреждений: {len(open_alerts)}")

    # ── Тест 6: аналитика ─────────────────────────────────────────────────────
    print("\n[ТЕСТ 6] Статистика по транзакциям...")
    stats = db.get_fraud_statistics()
    print(f"  ✓ Всего транзакций:     {stats.get('total_transactions')}")
    print(f"  ✓ Мошеннических:        {stats.get('fraud_count')}")
    print(f"  ✓ Заблокированных:      {stats.get('blocked_count')}")

    # ── Тест 7: журнал аудита ─────────────────────────────────────────────────
    print("\n[ТЕСТ 7] Журнал аудита...")
    log = db.get_audit_log()
    print(f"  ✓ Записей в журнале: {len(log)}")
    for entry in log[:3]:
        print(f"    [{entry['created_at']}] {entry['event_type']} {entry['entity_type']} id={entry['entity_id']}")

    db.close()
    os.remove(test_db_path)

    print("\n" + "=" * 60)
    print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ УСПЕШНО ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_database_tests()
