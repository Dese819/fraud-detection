"""
model.py — ансамблевая модель детекции мошеннических транзакций.

Ансамбль:
  - Random Forest Classifier   (supervised, основной классификатор)
  - Isolation Forest           (unsupervised детектор аномалий)
  - Logistic Regression        (линейный базовый классификатор)

Схема валидации (без утечки данных):
  1. Данные делятся стратифицированно на train / validation / test (60 / 20 / 20).
  2. Все преобразования (StandardScaler для Time и Amount и для LogReg)
     обучаются только на train и хранятся внутри модели.
  3. Порог классификации подбирается по F1 на validation.
  4. Итоговые метрики считаются один раз на test, который не участвовал
     ни в обучении, ни в подборе порога.
"""

import os
import pickle
import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "ensemble_v1.pkl")

V_COLS = [f"V{i}" for i in range(1, 29)]
# На вход модели подаются «сырые» признаки — нормализация делается внутри
RAW_FEATURES = V_COLS + ["Time", "Amount"]
# Признаки, на которых реально обучаются подмодели
MODEL_FEATURES = V_COLS + ["Time_scaled", "Amount_scaled"]


# ──────────────────────────────────────────────────────────────────────────────
# 1. ДАННЫЕ
# ──────────────────────────────────────────────────────────────────────────────

def load_data(csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Загрузить creditcard.csv. Возвращает сырые признаки (V1–V28, Time, Amount)
    и метку Class. Никакой нормализации здесь нет: scaler'ы обучаются
    только на train внутри модели, иначе статистика теста «протекает» в обучение.
    """
    print(f"[ДАННЫЕ] Загрузка файла {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"[ДАННЫЕ] Загружено {len(df):,} транзакций, "
          f"мошеннических: {df['Class'].sum()} ({df['Class'].mean() * 100:.3f}%)")
    return df[RAW_FEATURES].copy(), df["Class"].copy()


def split_data(X: pd.DataFrame, y: pd.Series,
               val_size: float = 0.2, test_size: float = 0.2,
               random_state: int = 42):
    """
    Стратифицированное разбиение на train / validation / test.
    По умолчанию 60 / 20 / 20.
    """
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    val_share = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_share, random_state=random_state, stratify=y_tmp)
    return X_train, X_val, X_test, y_train, y_val, y_test


# ──────────────────────────────────────────────────────────────────────────────
# 2. АНСАМБЛЕВАЯ МОДЕЛЬ
# ──────────────────────────────────────────────────────────────────────────────

class EnsembleFraudDetector:
    """
    score   = (w_rf * P_rf + w_if * S_if + w_lr * P_lr) / (w_rf + w_if + w_lr)
    y_pred  = 1, если score >= threshold

    S_if — outlier score Isolation Forest, приведённый к [0, 1].
    """

    def __init__(self, rf_weight: float = 0.50, if_weight: float = 0.30,
                 lr_weight: float = 0.20, threshold: float = 0.50,
                 random_state: int = 42):
        self.rf_weight = rf_weight
        self.if_weight = if_weight
        self.lr_weight = lr_weight
        self.threshold = threshold
        self.random_state = random_state

        self.rf = RandomForestClassifier(
            n_estimators=100, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=random_state)
        self.iso_forest = IsolationForest(
            n_estimators=100, contamination=0.002,  # ≈ доля мошенничества
            n_jobs=-1, random_state=random_state)
        self.lr = LogisticRegression(
            C=0.01, class_weight="balanced", solver="saga",
            max_iter=1000, random_state=random_state)

        self.time_scaler = StandardScaler()    # Time   → Time_scaled
        self.amount_scaler = StandardScaler()  # Amount → Amount_scaled
        self.lr_scaler = StandardScaler()      # все признаки для LogReg

        self.metrics: Dict = {}
        self.is_fit = False

    # ── Подготовка признаков ──────────────────────────────────────────────────

    def _features(self, X: pd.DataFrame) -> np.ndarray:
        """Сырые признаки → матрица MODEL_FEATURES (scaler'ы уже обучены на train)."""
        X = X[RAW_FEATURES]
        time_s = self.time_scaler.transform(X[["Time"]])
        amount_s = self.amount_scaler.transform(X[["Amount"]])
        return np.hstack([X[V_COLS].values, time_s, amount_s])

    # ── Обучение ──────────────────────────────────────────────────────────────

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "EnsembleFraudDetector":
        """Обучить scaler'ы и все компоненты ансамбля только на обучающей выборке."""
        print("[МОДЕЛЬ] Начало обучения ансамбля...")
        self.time_scaler.fit(X_train[["Time"]])
        self.amount_scaler.fit(X_train[["Amount"]])
        X_arr = self._features(X_train)
        y_arr = y_train.values

        print("  · Random Forest ...")
        self.rf.fit(X_arr, y_arr)

        print("  · Isolation Forest (только нормальные транзакции) ...")
        self.iso_forest.fit(X_arr[y_arr == 0])

        print("  · Logistic Regression ...")
        self.lr.fit(self.lr_scaler.fit_transform(X_arr), y_arr)

        self.is_fit = True
        print("[МОДЕЛЬ] Обучение завершено.")
        return self

    # ── Предсказание ──────────────────────────────────────────────────────────

    def predict_components(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Вероятности каждой подмодели и итоговый score ансамбля."""
        assert self.is_fit, "Модель не обучена. Вызовите fit() сначала."
        X_arr = self._features(X)
        p_rf = self.rf.predict_proba(X_arr)[:, 1]
        # decision_function < 0 для аномалий → логистическое преобразование в [0, 1]
        p_if = 1 / (1 + np.exp(5 * self.iso_forest.decision_function(X_arr)))
        p_lr = self.lr.predict_proba(self.lr_scaler.transform(X_arr))[:, 1]
        total_w = self.rf_weight + self.if_weight + self.lr_weight
        ensemble = (self.rf_weight * p_rf + self.if_weight * p_if
                    + self.lr_weight * p_lr) / total_w
        return {"rf": p_rf, "if": p_if, "lr": p_lr, "ensemble": ensemble}

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_components(X)["ensemble"]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def predict_single(self, features: Dict[str, float]) -> Dict[str, float]:
        """
        Онлайн-режим: одна транзакция.
        features — {V1..V28, Time, Amount}; ключи time/amount в нижнем регистре тоже принимаются.
        """
        row = {c: float(features.get(c, 0.0)) for c in V_COLS}
        row["Time"] = float(features.get("Time", features.get("time", 0.0)))
        row["Amount"] = float(features.get("Amount", features.get("amount", 0.0)))
        comps = self.predict_components(pd.DataFrame([row], columns=RAW_FEATURES))
        result = {k: float(v[0]) for k, v in comps.items()}
        result["label"] = int(result["ensemble"] >= self.threshold)
        return result

    # ── Порог и оценка качества ───────────────────────────────────────────────

    def find_optimal_threshold(self, X_val: pd.DataFrame, y_val: pd.Series) -> float:
        """Порог, максимизирующий F1. Вызывать только на validation, не на test."""
        y_prob = self.predict_proba(X_val)
        precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob)
        f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
        return float(thresholds[np.argmax(f1_scores[:-1])])

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        y_prob = self.predict_proba(X_test)
        y_pred = (y_prob >= self.threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "avg_precision": average_precision_score(y_test, y_prob),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "threshold": self.threshold,
        }

    def feature_importance(self, top: int = 10) -> Dict[str, float]:
        """Важность признаков по Random Forest."""
        imp = dict(zip(MODEL_FEATURES, self.rf.feature_importances_))
        return dict(sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:top])

    # ── Сохранение / загрузка ─────────────────────────────────────────────────

    def save(self, path: str = DEFAULT_MODEL_PATH):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[МОДЕЛЬ] Сохранена: {path}")

    @staticmethod
    def load(path: str = DEFAULT_MODEL_PATH) -> "EnsembleFraudDetector":
        # pickle загружает только модель, обученную вами же (main.py train)
        with open(path, "rb") as f:
            model = pickle.load(f)
        print(f"[МОДЕЛЬ] Загружена: {path}")
        return model


# ──────────────────────────────────────────────────────────────────────────────
# 3. ПЕЧАТЬ РЕЗУЛЬТАТОВ
# ──────────────────────────────────────────────────────────────────────────────

def print_metrics(metrics: Dict, label: str = "Ансамбль"):
    print(f"\n{'=' * 55}")
    print(f"  МЕТРИКИ КАЧЕСТВА НА TEST — {label}")
    print(f"{'=' * 55}")
    print(f"  Порог (подобран на validation): {metrics['threshold']:.4f}")
    print(f"  Accuracy:                       {metrics['accuracy']:.4f}")
    print(f"  Precision:                      {metrics['precision']:.4f}")
    print(f"  Recall:                         {metrics['recall']:.4f}")
    print(f"  F1-score:                       {metrics['f1']:.4f}")
    print(f"  ROC-AUC:                        {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC (Average Precision):     {metrics['avg_precision']:.4f}")
    print("\n  Матрица ошибок:")
    print(f"  TP={metrics['tp']:5d}  FP={metrics['fp']:5d}")
    print(f"  FN={metrics['fn']:5d}  TN={metrics['tn']:5d}")
    print(f"{'=' * 55}")


# ──────────────────────────────────────────────────────────────────────────────
# 4. ПОЛНЫЙ ЦИКЛ
# ──────────────────────────────────────────────────────────────────────────────

def train_and_evaluate(csv_path: str, model_path: str = DEFAULT_MODEL_PATH):
    """Загрузка → train/val/test → обучение → порог на val → оценка на test → сохранение."""
    X, y = load_data(csv_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"[ДАННЫЕ] train: {len(X_train):,} | validation: {len(X_val):,} | test: {len(X_test):,}")

    model = EnsembleFraudDetector()
    model.fit(X_train, y_train)

    model.threshold = model.find_optimal_threshold(X_val, y_val)
    print(f"[ПОРОГ] Оптимальный по F1 на validation: {model.threshold:.4f}")

    model.metrics = model.evaluate(X_test, y_test)
    model.metrics["fi"] = model.feature_importance()
    print_metrics(model.metrics, "EnsembleFraudDetector v1.1")
    model.save(model_path)
    return model


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "creditcard.csv")
    train_and_evaluate(csv)
