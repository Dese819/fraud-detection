# -*- coding: utf-8 -*-
"""
load_data.py — Загрузка датасета creditcard.csv в базу данных ИАД-системы.

Что делает:
  1. Читает creditcard.csv
  2. Нормализует признаки Time и Amount через обученную модель
  3. Пакетно вставляет транзакции в таблицу transactions
  4. Запускает ансамблевую модель и сохраняет предсказания в predictions
  5. Генерирует алерты для мошеннических транзакций

"""

import os, sys, json, time, argparse
import pandas as pd
import sqlite3

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from model import EnsembleFraudDetector, RAW_FEATURES, V_COLS  # noqa: E402

CSV_PATH    = os.path.join(BASE_DIR, "creditcard.csv")
MODEL_PATH  = os.path.join(BASE_DIR, "models", "ensemble_v1.pkl")
DB_PATH     = os.path.join(BASE_DIR, "fraud_detection.db")


# ══════════════════════════════════════════════════════════════════════════════
# 1. ЗАГРУЗКА МОДЕЛИ
# ══════════════════════════════════════════════════════════════════════════════

def load_model() -> EnsembleFraudDetector:
    print(f"[1/4] Загрузка модели из {MODEL_PATH} ...")
    m = EnsembleFraudDetector.load(MODEL_PATH)
    print(f"      threshold={m.threshold:.4f}")
    return m


# ══════════════════════════════════════════════════════════════════════════════
# 2. ПОДГОТОВКА ДАННЫХ
# ══════════════════════════════════════════════════════════════════════════════

def prepare_dataframe(csv_path: str, limit: int = None) -> pd.DataFrame:
    """Прочитать CSV. Нормализация Time/Amount выполняется внутри модели."""
    print(f"[2/4] Чтение CSV: {csv_path} ...")
    df = pd.read_csv(csv_path, nrows=limit)
    print(f"      Загружено: {len(df):,} строк  |  мошеннических: {df['Class'].sum()} "
          f"({df['Class'].mean()*100:.3f}%)")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3. ЗАГРУЗКА В БД
# ══════════════════════════════════════════════════════════════════════════════

def get_or_create_model_id(conn: sqlite3.Connection, model) -> int:
    """Получить id модели в таблице models, создать если нет."""
    row = conn.execute(
        "SELECT id FROM models WHERE name='EnsembleAntiFraud' AND is_active=1"
    ).fetchone()
    if row:
        return row[0]
    thr = model.threshold
    cursor = conn.execute(
        """INSERT INTO models
           (name, version, description, threshold, is_active)
           VALUES ('EnsembleAntiFraud','1.0.0',
                   'RF 50% + IsolationForest 30% + LogReg 20%', ?, 1)""",
        (thr,)
    )
    conn.commit()
    return cursor.lastrowid


def alert_level(prob: float) -> str:
    if prob >= 0.90: return "CRITICAL"
    if prob >= 0.70: return "HIGH"
    if prob >= 0.50: return "MEDIUM"
    return "LOW"


def alert_message(prob: float, amount: float) -> str:
    lvl = alert_level(prob)
    msgs = {
        "CRITICAL": f"Высоковероятное мошенничество (p={prob:.2%}). Сумма: {amount:.2f} EUR. Заблокировано автоматически.",
        "HIGH":     f"Подозрительная транзакция (p={prob:.2%}). Сумма: {amount:.2f} EUR. Требуется проверка.",
        "MEDIUM":   f"Аномальное поведение (p={prob:.2%}). Сумма: {amount:.2f} EUR. Рекомендуется верификация.",
        "LOW":      f"Незначительное отклонение (p={prob:.2%}). Сумма: {amount:.2f} EUR. Одобрено.",
    }
    return msgs[lvl]


BATCH = 500   # строк за одну транзакцию в БД


def load_to_db(df: pd.DataFrame, model, db_path: str,
               with_predictions: bool = True):
    print(f"[3/4] Подключение к БД: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")   # ускоряет пакетную запись

    # Создать схему если нужно
    from database import FraudDatabase
    db = FraudDatabase(db_path)
    db.conn = conn
    db.initialize_schema()

    model_id = get_or_create_model_id(conn, model)
    print(f"      model_id = {model_id}")

    thr    = model.threshold

    total   = len(df)
    n_fraud = 0
    n_alert = 0
    t0      = time.time()

    print(f"[4/4] Загрузка {total:,} транзакций (батч={BATCH}) ...")

    for batch_start in range(0, total, BATCH):
        chunk = df.iloc[batch_start: batch_start + BATCH]

        # ── транзакции ────────────────────────────────────────────────────
        tx_rows = []
        for _, row in chunk.iterrows():
            v_dict = {c: float(row[c]) for c in V_COLS}

            tx_rows.append((
                float(row["Time"]),
                float(row["Amount"]),
                json.dumps(v_dict),
                int(row["Class"]),
            ))

        # Получаем текущий максимальный id до вставки
        next_id = (conn.execute("SELECT COALESCE(MAX(id),0) FROM transactions").fetchone()[0]) + 1
        conn.executemany(
            "INSERT INTO transactions (transaction_time, amount, features_json, true_label) VALUES (?,?,?,?)",
            tx_rows
        )
        first_tx_id = next_id

        # ── предсказания ──────────────────────────────────────────────────
        if with_predictions:
            scores = model.predict_components(chunk[RAW_FEATURES])
            pred_rows   = []
            alert_info  = []  # (i, tx_id, prob, amount) для алертов

            for i, (_, row) in enumerate(chunk.iterrows()):
                tx_id   = first_tx_id + i
                prob    = float(scores["ensemble"][i])
                label   = int(prob >= thr)
                blocked = label == 1
                if blocked:
                    n_fraud += 1
                pred_rows.append((tx_id, model_id, label, prob, int(blocked)))
                if prob >= 0.30:
                    alert_info.append((tx_id, prob, float(row["Amount"])))

            # Узнаём first_pred_id перед вставкой
            next_pred_id = (conn.execute("SELECT COALESCE(MAX(id),0) FROM predictions").fetchone()[0]) + 1
            conn.executemany(
                "INSERT INTO predictions (transaction_id, model_id, predicted_label, fraud_probability, is_blocked) VALUES (?,?,?,?,?)",
                pred_rows
            )

            # Алерты с реальными prediction_id (pred для i-й строки = next_pred_id + offset)
            if alert_info:
                n_alert += len(alert_info)
                alert_rows = []
                for tx_id, prob, amount in alert_info:
                    # prediction_id = next_pred_id + (tx_id - first_tx_id)
                    pred_id = next_pred_id + (tx_id - first_tx_id)
                    alert_rows.append((
                        tx_id, pred_id,
                        alert_level(prob),
                        alert_message(prob, amount),
                    ))
                conn.executemany(
                    "INSERT INTO alerts (transaction_id, prediction_id, alert_level, message) VALUES (?,?,?,?)",
                    alert_rows
                )

        conn.commit()

        # Прогресс
        done = min(batch_start + BATCH, total)
        pct  = done / total * 100
        elapsed = time.time() - t0
        speed   = done / elapsed if elapsed > 0 else 0
        bar_len = 30
        filled  = int(bar_len * pct / 100)
        bar     = "█" * filled + "░" * (bar_len - filled)
        eta     = int((total - done) / speed) if speed > 0 else 0
        print(f"\r  [{bar}] {pct:5.1f}%  {done:>7,}/{total:,}  "
              f"{speed:,.0f} tx/s  ETA {eta}s  ", end="", flush=True)

    conn.close()
    elapsed = time.time() - t0
    print(f"\n\n{'='*55}")
    print(f"  ЗАГРУЗКА ЗАВЕРШЕНА")
    print(f"{'='*55}")
    print(f"  Всего транзакций:          {total:>10,}")
    print(f"  Время загрузки:            {elapsed:>10.1f} сек")
    print(f"  Скорость:                  {total/elapsed:>10,.0f} tx/с")
    if with_predictions:
        print(f"  Мошеннических (предсказ.): {n_fraud:>10,}")
        print(f"  Алертов создано:           {n_alert:>10,}")
    print(f"  База данных:               {db_path}")
    print(f"{'='*55}")


# ══════════════════════════════════════════════════════════════════════════════
# ТОЧКА ВХОДА
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка creditcard.csv в БД")
    parser.add_argument("--limit",      type=int, default=None,
                        help="Кол-во строк (по умолчанию — все 284 807)")
    parser.add_argument("--no-predict", action="store_true",
                        help="Не запускать модель, загрузить только транзакции")
    parser.add_argument("--csv",        default=CSV_PATH,
                        help=f"Путь к CSV (по умолчанию {CSV_PATH})")
    parser.add_argument("--db",         default=DB_PATH,
                        help=f"Путь к БД  (по умолчанию {DB_PATH})")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"[ОШИБКА] Файл не найден: {args.csv}")
        print("Убедитесь, что creditcard.csv лежит рядом с load_data.py")
        sys.exit(1)

    if not os.path.exists(MODEL_PATH):
        print(f"[ОШИБКА] Модель не найдена: {MODEL_PATH}")
        print("Сначала обучите модель: python main.py train")
        sys.exit(1)

    model = load_model()
    df    = prepare_dataframe(args.csv, limit=args.limit)
    load_to_db(df, model, args.db, with_predictions=not args.no_predict)
