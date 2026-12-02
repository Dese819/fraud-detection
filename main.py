"""
main.py — Главный модуль ИАД-системы детекции аномалий в банковских транзакциях.

Режимы запуска:
    python main.py train      — обучить модель и зарегистрировать в БД
    python main.py demo       — демонстрация работы системы в реальном времени
    python main.py report     — отчёт по статистике мошенничества
    python main.py test_db    — тестирование модуля базы данных

Курсовой проект: Интеллектуальная система детекции аномалий в банковских транзакциях
"""

import sys
import os
import time
import pandas as pd

from database import FraudDatabase
from model import EnsembleFraudDetector, train_and_evaluate, RAW_FEATURES

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CSV_PATH   = os.path.join(BASE_DIR, "creditcard.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "ensemble_v1.pkl")
DB_PATH    = os.path.join(BASE_DIR, "fraud_detection.db")


def raw_features(row: pd.Series) -> dict:
    """Сырые признаки транзакции (V1–V28, Time, Amount). Нормализация — внутри модели."""
    return {c: float(row[c]) for c in RAW_FEATURES}


# ──────────────────────────────────────────────────────────────────────────────
# РЕЖИМ 1: обучение модели
# ──────────────────────────────────────────────────────────────────────────────

def mode_train():
    print("\n" + "═" * 65)
    print("  ОБУЧЕНИЕ АНСАМБЛЕВОЙ МОДЕЛИ ДЕТЕКЦИИ МОШЕННИЧЕСТВА")
    print("═" * 65)

    if not os.path.exists(CSV_PATH):
        print(f"[ОШИБКА] Не найден {CSV_PATH}. Скачайте датасет (см. README).")
        return

    model = train_and_evaluate(CSV_PATH, MODEL_PATH)

    db = FraudDatabase(DB_PATH)
    db.connect()
    db.initialize_schema()
    model_id = db.register_model(
        name="EnsembleAntiFraud",
        version="1.1.0",
        description="Random Forest 50% + Isolation Forest 30% + Logistic Regression 20%",
        metrics=model.metrics,
        threshold=model.threshold,
        model_path=MODEL_PATH,
    )
    db.close()
    print(f"\n[БД] Модель зарегистрирована, id={model_id}")
    print("[✓] Обучение завершено.\n")


# ──────────────────────────────────────────────────────────────────────────────
# РЕЖИМ 2: демонстрация в реальном времени
# ──────────────────────────────────────────────────────────────────────────────

def mode_demo():
    print("\n" + "═" * 65)
    print("  ДЕМОНСТРАЦИЯ: АНАЛИЗ ТРАНЗАКЦИЙ В РЕЖИМЕ РЕАЛЬНОГО ВРЕМЕНИ")
    print("═" * 65)

    if not os.path.exists(MODEL_PATH):
        print("[ОШИБКА] Модель не обучена. Запустите: python main.py train")
        return

    model = EnsembleFraudDetector.load(MODEL_PATH)

    # загрузка нескольких тестовых транзакций
    df = pd.read_csv(CSV_PATH)
    fraud_samples  = df[df["Class"] == 1].sample(5, random_state=42)
    normal_samples = df[df["Class"] == 0].sample(10, random_state=42)
    demo_df = pd.concat([fraud_samples, normal_samples]).sample(frac=1, random_state=7)

    db = FraudDatabase(DB_PATH)
    db.connect()
    db.initialize_schema()
    active_model = db.get_active_model("EnsembleAntiFraud")
    model_id     = active_model["id"] if active_model else 1

    status_map = {0: "✅ ОДОБРЕНА", 1: "🚫 ЗАБЛОКИРОВАНА"}

    print(f"\n{'ID':>4} | {'Сумма':>9} | {'Факт':>5} | {'P(fraud)':>9} | {'Решение'}")
    print("-" * 65)

    for _, row in demo_df.iterrows():
        features = raw_features(row)

        tx_id = db.insert_transaction(
            transaction_time=float(row["Time"]),
            amount=float(row["Amount"]),
            features=features,
            true_label=int(row["Class"]),
        )

        result = model.predict_single(features)
        label, prob = result["label"], result["ensemble"]
        blocked      = (label == 1)

        pred_id = db.save_prediction(
            transaction_id=tx_id,
            model_id=model_id,
            predicted_label=label,
            fraud_probability=prob,
            is_blocked=blocked,
        )

        if blocked or prob > 0.30:
            db.create_alert(tx_id, pred_id, prob, float(row["Amount"]))

        true_str = "МОШЕН" if row["Class"] == 1 else "норма"
        print(f"{tx_id:>4} | {row['Amount']:>9.2f} | {true_str:>5} | "
              f"{prob:>8.2%}  | {status_map[label]}")
        time.sleep(0.05)    # имитация реального времени

    db.close()
    print("\n[✓] Демонстрация завершена.\n")


# ──────────────────────────────────────────────────────────────────────────────
# РЕЖИМ 3: отчёт
# ──────────────────────────────────────────────────────────────────────────────

def mode_report():
    print("\n" + "═" * 65)
    print("  ОТЧЁТ ПО СТАТИСТИКЕ МОШЕННИЧЕСКИХ ТРАНЗАКЦИЙ")
    print("═" * 65)

    if not os.path.exists(DB_PATH):
        print("[ОШИБКА] База данных не найдена. Запустите demo-режим сначала.")
        return

    db = FraudDatabase(DB_PATH)
    db.connect()

    stats = db.get_fraud_statistics()
    print(f"\nОбщая статистика:")
    print(f"  Всего транзакций проверено:  {stats.get('total_transactions', 0)}")
    print(f"  Мошеннических обнаружено:    {stats.get('fraud_count', 0)}")
    print(f"  Легитимных:                  {stats.get('legit_count', 0)}")
    print(f"  Заблокировано:               {stats.get('blocked_count', 0)}")

    alerts = db.get_open_alerts()
    print(f"\nОткрытых предупреждений: {len(alerts)}")
    for a in alerts[:5]:
        print(f"  [{a['alert_level']:8}] {a['message'][:60]}...")

    recent = db.get_recent_transactions(5)
    print(f"\nПоследние {len(recent)} транзакций:")
    for t in recent:
        print(f"  id={t['id']:4}  amount={t['amount']:8.2f}  "
              f"label={t['true_label']}  time={t['created_at']}")

    db.close()
    print()


# ──────────────────────────────────────────────────────────────────────────────
# РЕЖИМ 4: тест БД
# ──────────────────────────────────────────────────────────────────────────────

def mode_test_db():
    from database import run_database_tests
    run_database_tests()


# ──────────────────────────────────────────────────────────────────────────────
# ТОЧКА ВХОДА
# ──────────────────────────────────────────────────────────────────────────────

MODES = {
    "train":   mode_train,
    "demo":    mode_demo,
    "report":  mode_report,
    "test_db": mode_test_db,
}

HELP = """
Использование:
  python main.py train      — обучить и сохранить ансамблевую модель
  python main.py demo       — запустить демо детекции в реальном времени
  python main.py report     — показать статистику мошенничества из БД
  python main.py test_db    — прогнать тесты модуля базы данных
"""

if __name__ == "__main__":
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    if cmd in MODES:
        MODES[cmd]()
    else:
        print(HELP)
