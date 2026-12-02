"""
Тесты корректности пайплайна: нет утечки данных между выборками,
scaler'ы обучены только на train, предсказания воспроизводимы.

Запуск: pytest -q
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import RAW_FEATURES, EnsembleFraudDetector, split_data  # noqa: E402


@pytest.fixture(scope="module")
def data():
    """Синтетический датасет в формате creditcard.csv (1% мошенничества)."""
    rng = np.random.default_rng(0)
    n = 5000
    y = (rng.random(n) < 0.01).astype(int)
    X = pd.DataFrame({f"V{i}": rng.normal(size=n) + y * (2 if i in (4, 14) else 0)
                      for i in range(1, 29)})
    X["Time"] = rng.uniform(0, 172_792, n)
    X["Amount"] = rng.exponential(88, n)
    return X[RAW_FEATURES], pd.Series(y, name="Class")


@pytest.fixture(scope="module")
def fitted(data):
    X, y = data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    model = EnsembleFraudDetector().fit(X_train, y_train)
    return model, (X_train, X_val, X_test, y_train, y_val, y_test)


def test_split_is_disjoint_and_stratified(data):
    X, y = data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    idx = [set(X_train.index), set(X_val.index), set(X_test.index)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert len(X_train) + len(X_val) + len(X_test) == len(X)
    for part in (y_train, y_val, y_test):
        assert abs(part.mean() - y.mean()) < 0.005


def test_scalers_fitted_on_train_only(fitted):
    model, (X_train, *_rest) = fitted
    assert model.time_scaler.mean_[0] == pytest.approx(X_train["Time"].mean())
    assert model.amount_scaler.mean_[0] == pytest.approx(X_train["Amount"].mean())


def test_probabilities_in_range_and_deterministic(fitted):
    model, (_, _, X_test, *_rest) = fitted
    p1 = model.predict_proba(X_test)
    p2 = model.predict_proba(X_test)
    assert np.all((p1 >= 0) & (p1 <= 1))
    # n_jobs=-1 суммирует деревья параллельно → допускаем шум ~1e-16
    np.testing.assert_allclose(p1, p2, atol=1e-12)


def test_single_matches_batch(fitted):
    model, (_, _, X_test, *_rest) = fitted
    row = X_test.iloc[0]
    single = model.predict_single(row.to_dict())["ensemble"]
    batch = model.predict_proba(X_test.iloc[[0]])[0]
    assert single == pytest.approx(batch)


def test_threshold_from_validation_is_valid(fitted):
    model, (_, X_val, _, _, y_val, _) = fitted
    thr = model.find_optimal_threshold(X_val, y_val)
    assert 0 < thr < 1
