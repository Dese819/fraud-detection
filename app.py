# -*- coding: utf-8 -*-
"""
app.py — Flask-сервер ИАД-системы детекции аномалий в банковских транзакциях.

Связывает реальную ML-модель (model.py) с базой данных (database.py)
и веб-интерфейсом (HTML встроен в этот файл).

Запуск:
    python app.py
Затем открыть http://127.0.0.1:5000 в браузере.
"""

import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template_string, request, jsonify
from database import FraudDatabase
from model import EnsembleFraudDetector

app = Flask(__name__)

# ── Пути ─────────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "ensemble_v1.pkl")
DB_PATH    = os.path.join(os.path.dirname(__file__), "fraud_detection.db")

# ── Загрузка модели при старте ────────────────────────────────────────────────
_model = None

def get_model() -> EnsembleFraudDetector:
    """Загрузить модель, обученную командой `python main.py train`."""
    global _model
    if _model is None:
        _model = EnsembleFraudDetector.load(MODEL_PATH)
        print(f"[APP] Модель загружена, threshold={_model.threshold:.4f}")
    return _model


def _get_threshold():
    return get_model().threshold


def _get_metrics():
    """Метрики на test, сохранённые в модели при обучении."""
    return getattr(get_model(), "metrics", {}) or {}


def init_db():
    db = FraudDatabase(DB_PATH)
    db.connect()
    db.initialize_schema()
    metrics = _get_metrics()

    existing = db.get_active_model("EnsembleAntiFraud")
    if not existing:
        # Первый запуск — регистрируем модель
        db.register_model(
            name="EnsembleAntiFraud",
            version="1.1.0",
            description="RF 50% + IsolationForest 30% + LogReg 20%",
            metrics={
                "accuracy":  metrics.get("accuracy",  0),
                "precision": metrics.get("precision", 0),
                "recall":    metrics.get("recall",    0),
                "f1":        metrics.get("f1",        0),
                "roc_auc":   metrics.get("roc_auc",   0),
                "tp":        metrics.get("tp", 0),
                "fp":        metrics.get("fp", 0),
                "fn":        metrics.get("fn", 0),
                "tn":        metrics.get("tn", 0),
            },
            threshold=_get_threshold(),
            model_path=MODEL_PATH,
        )
    else:
        # Модель уже есть — обновить метрики если tp/tn == 0
        if (existing.get("tp") or 0) == 0 and metrics:
            db.conn.execute(
                """UPDATE models SET
                    accuracy=?, precision_score=?, recall_score=?,
                    f1_score=?, roc_auc=?, threshold=?,
                    tp=?, fp=?, fn=?, tn=?
                   WHERE name='EnsembleAntiFraud' AND is_active=1""",
                (
                    metrics.get("accuracy",  0),
                    metrics.get("precision", 0),
                    metrics.get("recall",    0),
                    metrics.get("f1",        0),
                    metrics.get("roc_auc",   0),
                    _get_threshold(),
                    metrics.get("tp", 0),
                    metrics.get("fp", 0),
                    metrics.get("fn", 0),
                    metrics.get("tn", 0),
                )
            )
            db.conn.commit()
            print("[DB] Метрики модели обновлены.")
    db.close()


# ── Предсказание ──────────────────────────────────────────────────────────────

def predict(raw: dict) -> dict:
    """Прогнать одну транзакцию через ансамбль. raw = {V1..V28, time, amount}."""
    m = get_model()
    r = m.predict_single(raw)
    return {
        "rf": round(r["rf"], 4), "if": round(r["if"], 4), "lr": round(r["lr"], 4),
        "ensemble": round(r["ensemble"], 4), "label": r["label"],
        "blocked": r["label"] == 1, "threshold": round(m.threshold, 4),
    }


# ── REST API ──────────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """POST /api/predict — проверить одну транзакцию."""
    data    = request.get_json()
    raw     = data.get("features", data)
    amount  = float(raw.get("amount", 0))
    time_v  = float(raw.get("time",   0))

    features = {f"V{i}": float(raw.get(f"V{i}", 0)) for i in range(1, 29)}
    result   = predict(raw)

    # Сохранить в БД
    db = FraudDatabase(DB_PATH)
    db.connect()
    active_model = db.get_active_model("EnsembleAntiFraud")
    model_id     = active_model["id"] if active_model else 1

    tx_id   = db.insert_transaction(time_v, amount, features)
    pred_id = db.save_prediction(tx_id, model_id,
                                  result["label"], result["ensemble"],
                                  result["blocked"])
    alert_id = None
    if result["ensemble"] >= 0.30:
        alert_id = db.create_alert(tx_id, pred_id, result["ensemble"], amount)

    db.close()

    return jsonify({
        "transaction_id": tx_id,
        "prediction_id":  pred_id,
        "alert_id":       alert_id,
        **result,
    })


@app.route("/api/stats")
def api_stats():
    """GET /api/stats — сводная статистика из БД."""
    db = FraudDatabase(DB_PATH)
    db.connect()
    stats   = db.get_fraud_statistics()
    alerts  = db.get_open_alerts()
    db.close()
    return jsonify({**stats, "open_alerts": len(alerts)})


@app.route("/api/log")
def api_log():
    """GET /api/log — последние транзакции с предсказаниями."""
    limit = int(request.args.get("limit", 50))
    db    = FraudDatabase(DB_PATH)
    db.connect()
    rows  = db.conn.execute(
        """SELECT t.id, t.transaction_time, t.amount, t.created_at,
                  p.predicted_label, p.fraud_probability, p.is_blocked,
                  m.name AS model_name
           FROM transactions t
           LEFT JOIN predictions p ON t.id = p.transaction_id
           LEFT JOIN models m ON p.model_id = m.id
           ORDER BY t.created_at DESC LIMIT ?""",
        (limit,)
    ).fetchall()
    db.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/alerts")
def api_alerts():
    """GET /api/alerts — открытые предупреждения."""
    db     = FraudDatabase(DB_PATH)
    db.connect()
    alerts = db.get_open_alerts()
    db.close()
    return jsonify(alerts)


@app.route("/api/alerts/<int:alert_id>/resolve", methods=["POST"])
def api_resolve_alert(alert_id):
    """POST /api/alerts/{id}/resolve — закрыть предупреждение."""
    db = FraudDatabase(DB_PATH)
    db.connect()
    db.resolve_alert(alert_id)
    db.close()
    return jsonify({"ok": True, "alert_id": alert_id})


@app.route("/api/model")
def api_model():
    """GET /api/model — метрики обученной модели."""
    metrics = _get_metrics()
    fi = metrics.get("fi") or get_model().feature_importance()
    top_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10]
    # confusion matrix: сначала из pkl, потом из БД
    tp = metrics.get("tp") or 0
    fp = metrics.get("fp") or 0
    fn = metrics.get("fn") or 0
    tn = metrics.get("tn") or 0

    # Если всё ещё нули — читаем из таблицы models в БД
    if tp == 0 and tn == 0:
        try:
            db = FraudDatabase(DB_PATH)
            db.connect()
            row = db.get_active_model("EnsembleAntiFraud")
            db.close()
            if row:
                tp = row.get("tp") or 0
                fp = row.get("fp") or 0
                fn = row.get("fn") or 0
                tn = row.get("tn") or 0
        except Exception:
            pass

    return jsonify({
        "name":       "EnsembleAntiFraud",
        "version":    "1.1.0",
        "threshold":  round(_get_threshold(), 4),
        "accuracy":   round(float(metrics.get("accuracy",  0) or 0), 4),
        "precision":  round(float(metrics.get("precision", 0) or 0), 4),
        "recall":     round(float(metrics.get("recall",    0) or 0), 4),
        "f1":         round(float(metrics.get("f1",        0) or 0), 4),
        "roc_auc":    round(float(metrics.get("roc_auc",   0) or 0), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "feature_importance": dict(top_fi),
        "weights": {"rf": 0.50, "if": 0.30, "lr": 0.20},
    })


# ── Главная страница (inline HTML) ────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>АнтиФрод ИАД-Система | Процессинговый центр</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@300;400;500;600;700&display=swap');
:root{--bg:#07090f;--surface:#0d1117;--card:#111620;--border:#1e2533;--accent:#00d4ff;--accent2:#7c3aed;--danger:#ef4444;--warn:#f59e0b;--ok:#10b981;--text:#e2e8f0;--muted:#64748b;}
*{margin:0;padding:0;box-sizing:border-box;}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;overflow-x:hidden;}
.layout{display:grid;grid-template-columns:220px 1fr;grid-template-rows:60px 1fr;min-height:100vh;}
.topbar{grid-column:1/-1;display:flex;align-items:center;gap:16px;background:var(--surface);border-bottom:1px solid var(--border);padding:0 24px;}
.logo{font-family:'JetBrains Mono',monospace;font-weight:700;font-size:14px;color:var(--accent);letter-spacing:2px;}
.logo span{color:var(--text);}
.status-pill{margin-left:auto;display:flex;align-items:center;gap:6px;font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--ok);}
.dot{width:7px;height:7px;border-radius:50%;background:var(--ok);animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}
.clock{font-family:'JetBrains Mono',monospace;font-size:12px;color:var(--muted);margin-left:16px;}
.sidebar{background:var(--surface);border-right:1px solid var(--border);padding:20px 0;}
.nav-item{display:flex;align-items:center;gap:10px;padding:11px 20px;cursor:pointer;font-size:13px;color:var(--muted);transition:all .2s;border-left:3px solid transparent;}
.nav-item:hover{color:var(--text);background:rgba(255,255,255,.03);}
.nav-item.active{color:var(--accent);border-left-color:var(--accent);background:rgba(0,212,255,.05);}
.nav-icon{font-size:16px;width:20px;text-align:center;}
.nav-section{font-size:10px;color:var(--muted);padding:16px 20px 6px;letter-spacing:1.5px;font-weight:600;}
.main{padding:24px;overflow-y:auto;}
.page{display:none;}.page.active{display:block;animation:fadeIn .3s;}
@keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.page-title{font-size:20px;font-weight:700;margin-bottom:6px;}
.page-sub{font-size:13px;color:var(--muted);margin-bottom:24px;}
.cards-row{display:grid;gap:16px;margin-bottom:24px;}
.c4{grid-template-columns:repeat(4,1fr);}.c2{grid-template-columns:repeat(2,1fr);}.c3{grid-template-columns:repeat(3,1fr);}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:18px;}
.card-label{font-size:11px;color:var(--muted);letter-spacing:1px;font-weight:600;margin-bottom:8px;}
.card-value{font-size:28px;font-weight:700;font-family:'JetBrains Mono',monospace;}
.card-sub{font-size:12px;color:var(--muted);margin-top:4px;}
.card.accent{border-color:rgba(0,212,255,.3);}.card.danger{border-color:rgba(239,68,68,.3);}.card.ok{border-color:rgba(16,185,129,.3);}.card.warn{border-color:rgba(245,158,11,.3);}
.val-accent{color:var(--accent);}.val-danger{color:var(--danger);}.val-ok{color:var(--ok);}.val-warn{color:var(--warn);}
.chart-card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:20px;}
.chart-title{font-size:13px;font-weight:600;margin-bottom:16px;}
canvas{max-height:220px;}
table{width:100%;border-collapse:collapse;font-size:13px;}
th{text-align:left;padding:10px 14px;font-size:11px;color:var(--muted);letter-spacing:1px;font-weight:600;border-bottom:1px solid var(--border);}
td{padding:10px 14px;border-bottom:1px solid rgba(30,37,51,.6);}
tr:hover td{background:rgba(255,255,255,.02);}
.badge{display:inline-flex;align-items:center;gap:4px;padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;}
.badge.fraud{background:rgba(239,68,68,.15);color:var(--danger);}
.badge.ok{background:rgba(16,185,129,.15);color:var(--ok);}
.badge.warn{background:rgba(245,158,11,.15);color:var(--warn);}
.badge.crit{background:rgba(239,68,68,.25);color:#ff6b6b;}
.badge.block{background:rgba(239,68,68,.2);color:var(--danger);border:1px solid rgba(239,68,68,.3);}
.badge.pass{background:rgba(16,185,129,.15);color:var(--ok);}
.form-group{display:flex;flex-direction:column;gap:5px;}
.form-group label{font-size:11px;color:var(--muted);font-weight:600;letter-spacing:.8px;}
.form-group input,.form-group select{background:var(--surface);border:1px solid var(--border);color:var(--text);padding:9px 12px;border-radius:7px;font-family:'JetBrains Mono',monospace;font-size:13px;outline:none;transition:border-color .2s;}
.form-group input:focus{border-color:var(--accent);}
.btn{padding:11px 24px;border-radius:8px;border:none;cursor:pointer;font-weight:600;font-size:14px;transition:all .2s;font-family:'Inter',sans-serif;}
.btn-primary{background:var(--accent);color:#000;}.btn-primary:hover{filter:brightness(1.1);transform:translateY(-1px);}
.btn-secondary{background:rgba(255,255,255,.06);color:var(--text);border:1px solid var(--border);}.btn-secondary:hover{background:rgba(255,255,255,.1);}
.result-panel{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:24px;margin-top:20px;display:none;}
.result-panel.show{display:block;animation:fadeIn .4s;}
.result-main{display:flex;gap:32px;align-items:center;margin-bottom:20px;}
.gauge-wrap{position:relative;width:130px;height:130px;flex-shrink:0;}
.gauge-wrap canvas{width:130px!important;height:130px!important;}
.gauge-label{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;}
.gauge-pct{font-size:26px;font-weight:700;font-family:'JetBrains Mono',monospace;}
.gauge-sub{font-size:10px;color:var(--muted);font-weight:600;}
.comp-bars{display:flex;flex-direction:column;gap:8px;}
.comp-bar{display:flex;align-items:center;gap:10px;font-size:12px;}
.comp-name{width:130px;color:var(--muted);font-family:'JetBrains Mono',monospace;font-size:11px;}
.bar-bg{flex:1;height:6px;background:var(--border);border-radius:3px;overflow:hidden;}
.bar-fg{height:100%;border-radius:3px;transition:width .8s cubic-bezier(.4,0,.2,1);}
.comp-val{width:50px;text-align:right;font-family:'JetBrains Mono',monospace;font-size:11px;}
.alert-item{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:14px 18px;margin-bottom:10px;display:flex;align-items:center;gap:14px;transition:border-color .2s;}
.alert-item:hover{border-color:var(--accent);}
.alert-icon{font-size:20px;flex-shrink:0;}
.alert-body{flex:1;}
.alert-title{font-size:13px;font-weight:600;margin-bottom:2px;}
.alert-meta{font-size:11px;color:var(--muted);font-family:'JetBrains Mono',monospace;}
.btn-sm{padding:5px 12px;font-size:12px;border-radius:5px;border:1px solid var(--border);cursor:pointer;background:transparent;color:var(--text);transition:all .2s;}
.btn-sm:hover{background:var(--border);}
.btn-sm.danger{border-color:rgba(239,68,68,.4);color:var(--danger);}
.btn-sm.danger:hover{background:rgba(239,68,68,.1);}
.progress-bar{height:6px;background:var(--border);border-radius:3px;overflow:hidden;margin-top:6px;}
.progress-fill{height:100%;border-radius:3px;}
.metric-row{display:flex;align-items:center;justify-content:space-between;padding:10px 0;border-bottom:1px solid var(--border);font-size:13px;}
.metric-row:last-child{border:none;}
.loading{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;padding:20px;}
.spinner{width:16px;height:16px;border:2px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:spin .8s linear infinite;}
@keyframes spin{to{transform:rotate(360deg)}}
::-webkit-scrollbar{width:5px;}::-webkit-scrollbar-track{background:transparent;}::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
</style>
</head>
<body>
<div class="layout">
<header class="topbar">
  <div class="logo">ANTI<span>FRAUD</span> &nbsp;·&nbsp; <span style="color:var(--muted);font-size:12px">ИАД-СИСТЕМА v1.0 &nbsp;|&nbsp; Python + scikit-learn</span></div>
  <div class="status-pill"><div class="dot"></div> Модель активна</div>
  <div class="clock" id="clock">—</div>
</header>

<nav class="sidebar">
  <div class="nav-section">МОНИТОРИНГ</div>
  <div class="nav-item active" onclick="nav('dashboard',this)"><span class="nav-icon">◈</span> Дашборд</div>
  <div class="nav-section">АНАЛИЗ</div>
  <div class="nav-item" onclick="nav('check',this)"><span class="nav-icon">⌖</span> Проверить транзакцию</div>
  <div class="nav-item" onclick="nav('log',this)"><span class="nav-icon">≡</span> Журнал транзакций</div>
  <div class="nav-section">СИСТЕМА</div>
  <div class="nav-item" onclick="nav('alerts',this)">
    <span class="nav-icon">◬</span> Предупреждения
    <span id="alert-badge" style="display:none;margin-left:auto;background:var(--danger);color:#fff;font-size:10px;padding:1px 6px;border-radius:10px;font-weight:700">0</span>
  </div>
  <div class="nav-item" onclick="nav('model',this)"><span class="nav-icon">◉</span> Модель</div>
</nav>

<main class="main">

<!-- DASHBOARD -->
<div id="page-dashboard" class="page active">
  <div class="page-title">Дашборд</div>
  <div class="page-sub">Статистика из базы данных в реальном времени</div>
  <div class="cards-row c4">
    <div class="card accent"><div class="card-label">ТРАНЗАКЦИЙ ПРОВЕРЕНО</div><div class="card-value val-accent" id="d-total">—</div><div class="card-sub">из базы данных</div></div>
    <div class="card danger"><div class="card-label">МОШЕННИЧЕСКИХ</div><div class="card-value val-danger" id="d-fraud">—</div><div class="card-sub" id="d-pct">—</div></div>
    <div class="card ok"><div class="card-label">ЗАБЛОКИРОВАНО</div><div class="card-value val-ok" id="d-blocked">—</div><div class="card-sub">авто-блокировка</div></div>
    <div class="card warn"><div class="card-label">ОТКРЫТЫХ АЛЕРТОВ</div><div class="card-value val-warn" id="d-alerts">—</div><div class="card-sub">требуют проверки</div></div>
  </div>
  <div class="cards-row c2">
    <div class="chart-card"><div class="chart-title">Распределение предсказаний</div><canvas id="ch-pie"></canvas></div>
    <div class="card">
      <div class="card-label" style="margin-bottom:12px">МЕТРИКИ МОДЕЛИ (из обучения)</div>
      <div id="d-metrics"></div>
      <button class="btn btn-secondary" style="margin-top:14px;font-size:12px;padding:8px 16px" onclick="nav('model',document.querySelectorAll('.nav-item')[4])">Подробнее →</button>
    </div>
  </div>
</div>

<!-- CHECK -->
<div id="page-check" class="page">
  <div class="page-title">Проверить транзакцию</div>
  <div class="page-sub">Данные отправляются на Flask-сервер → реальная ML-модель → результат сохраняется в SQLite</div>
  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:14px;font-weight:600">ОСНОВНЫЕ ПАРАМЕТРЫ</div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px">
      <div class="form-group"><label>СУММА ТРАНЗАКЦИИ (EUR)</label><input type="number" id="inp-amount" value="150.00" step="0.01"></div>
      <div class="form-group"><label>ВРЕМЯ (секунды от начала)</label><input type="number" id="inp-time" value="43200"></div>
    </div>
    <div style="font-size:12px;color:var(--muted);margin-bottom:10px;font-weight:600">PCA-ПРИЗНАКИ V1–V14</div>
    <div style="display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin-bottom:14px" id="v1"></div>
    <div style="font-size:12px;color:var(--muted);margin-bottom:10px;font-weight:600">PCA-ПРИЗНАКИ V15–V28</div>
    <div style="display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin-bottom:18px" id="v2"></div>
    <div style="display:flex;gap:12px;flex-wrap:wrap">
      <button class="btn btn-primary" onclick="checkTx()">⌖ Анализировать (реальная модель)</button>
      <button class="btn btn-secondary" onclick="genRandom(false)">⟳ Случайная транзакция</button>
      <button class="btn btn-secondary" style="border-color:rgba(239,68,68,.4);color:var(--danger)" onclick="genRandom(true)">☠ Подозрительная транзакция</button>
    </div>
    <div id="check-loading" style="display:none" class="loading"><div class="spinner"></div>Отправляем на сервер → модель анализирует...</div>
  </div>
  <div id="result-panel" class="result-panel">
    <div style="font-size:11px;color:var(--muted);margin-bottom:16px;font-family:'JetBrains Mono',monospace" id="res-meta">—</div>
    <div class="result-main">
      <div class="gauge-wrap"><canvas id="gauge"></canvas>
        <div class="gauge-label"><div class="gauge-pct" id="gauge-pct">—</div><div class="gauge-sub">P(ФРОД)</div></div>
      </div>
      <div style="flex:1">
        <div style="font-size:20px;font-weight:700;margin-bottom:6px" id="res-verdict">—</div>
        <div style="font-size:13px;color:var(--muted);margin-bottom:14px" id="res-sub">—</div>
        <div class="comp-bars">
          <div style="font-size:11px;color:var(--muted);margin-bottom:6px;font-weight:600">КОМПОНЕНТЫ АНСАМБЛЯ (реальные значения):</div>
          <div class="comp-bar"><div class="comp-name">Random Forest (50%)</div><div class="bar-bg"><div class="bar-fg" id="b-rf" style="width:0;background:var(--accent)"></div></div><div class="comp-val" id="v-rf">—</div></div>
          <div class="comp-bar"><div class="comp-name">Isolation Forest (30%)</div><div class="bar-bg"><div class="bar-fg" id="b-if" style="width:0;background:var(--accent2)"></div></div><div class="comp-val" id="v-if">—</div></div>
          <div class="comp-bar"><div class="comp-name">Log. Regression (20%)</div><div class="bar-bg"><div class="bar-fg" id="b-lr" style="width:0;background:var(--ok)"></div></div><div class="comp-val" id="v-lr">—</div></div>
        </div>
      </div>
      <div style="text-align:center"><div style="font-size:52px;margin-bottom:10px" id="res-icon">—</div><span class="badge" id="res-badge" style="font-size:14px;padding:6px 18px">—</span></div>
    </div>
    <div style="border-top:1px solid var(--border);padding-top:16px;display:grid;grid-template-columns:repeat(5,1fr);gap:12px" id="res-details"></div>
  </div>
</div>

<!-- LOG -->
<div id="page-log" class="page">
  <div class="page-title">Журнал транзакций</div>
  <div class="page-sub">Все транзакции из базы данных SQLite</div>
  <div class="card" style="padding:0;overflow:hidden">
    <div style="display:flex;align-items:center;justify-content:space-between;padding:12px 18px;border-bottom:1px solid var(--border)">
      <span style="font-size:13px;font-weight:600">Транзакции из БД</span>
      <button class="btn btn-secondary" style="font-size:12px;padding:7px 14px" onclick="loadLog()">⟳ Обновить</button>
    </div>
    <table><thead><tr><th>ID</th><th>ВРЕМЯ</th><th>СУММА</th><th>P(ФРОД)</th><th>МОДЕЛЬ</th><th>СТАТУС</th><th>РЕШЕНИЕ</th></tr></thead>
    <tbody id="log-body"></tbody></table>
    <div style="padding:10px 18px;font-size:12px;color:var(--muted);border-top:1px solid var(--border)">Записей: <span id="log-cnt">0</span></div>
  </div>
</div>

<!-- ALERTS -->
<div id="page-alerts" class="page">
  <div class="page-title">Предупреждения</div>
  <div class="page-sub">Предупреждения из базы данных</div>
  <div style="display:flex;gap:10px;margin-bottom:16px">
    <button class="btn btn-secondary" style="font-size:12px;padding:8px 16px" onclick="loadAlerts()">⟳ Обновить из БД</button>
  </div>
  <div id="alerts-list"></div>
  <div id="alerts-empty" style="display:none;text-align:center;padding:60px;color:var(--muted)">
    <div style="font-size:48px;margin-bottom:12px">✓</div>
    <div style="font-size:16px;font-weight:600">Нет открытых предупреждений</div>
  </div>
</div>

<!-- MODEL -->
<div id="page-model" class="page">
  <div class="page-title">Сведения о модели</div>
  <div class="page-sub">Реальная обученная модель — данные загружаются с сервера (/api/model)</div>
  <div class="cards-row c3">
    <div class="card accent"><div class="card-label">АРХИТЕКТУРА</div><div style="font-size:15px;font-weight:700;margin-top:6px;font-family:'JetBrains Mono',monospace;color:var(--accent)">RF + IF + LR</div></div>
    <div class="card"><div class="card-label">ПОРОГ τ*</div><div class="card-value val-accent" id="m-thr">—</div><div class="card-sub">оптимальный по F1</div></div>
    <div class="card"><div class="card-label">ROC-AUC</div><div class="card-value val-ok" id="m-auc">—</div></div>
  </div>
  <div class="cards-row c2">
    <div class="card"><div class="card-label" style="margin-bottom:14px">МЕТРИКИ КАЧЕСТВА</div><div id="m-metrics"></div></div>
    <div class="chart-card"><div class="chart-title">Матрица ошибок</div><canvas id="ch-cm"></canvas></div>
  </div>
  <div class="chart-card"><div class="chart-title">Важность признаков (Random Forest)</div><canvas id="ch-fi" style="max-height:200px"></canvas></div>
</div>

</main>
</div>

<script>
// ══ nav ══════════════════════════════════════════════════════════
function nav(id, el){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n=>n.classList.remove('active'));
  document.getElementById('page-'+id).classList.add('active');
  el.classList.add('active');
  if(id==='dashboard') loadDashboard();
  if(id==='log')       loadLog();
  if(id==='alerts')    loadAlerts();
  if(id==='model')     loadModel();
}
setInterval(()=>{document.getElementById('clock').textContent=new Date().toLocaleTimeString('ru-RU');},1000);

// ══ V-inputs ═════════════════════════════════════════════════════
function buildVInputs(){
  for(let i=1;i<=28;i++){
    const g=document.getElementById(i<=14?'v1':'v2');
    const d=document.createElement('div');
    d.className='form-group';
    d.innerHTML=`<label>V${i}</label><input type="number" id="v${i}" step="0.001" value="${(Math.random()*2-1).toFixed(3)}">`;
    g.appendChild(d);
  }
}
buildVInputs();

function genRandom(fraud){
  for(let i=1;i<=28;i++){
    let v = fraud?(Math.random()*6-3)*(i<=14?1.8:1):(Math.random()*2-1)*0.6;
    if(fraud&&i===14) v=-(Math.random()*5+2);
    if(fraud&&i===4)  v= Math.random()*4+1;
    document.getElementById('v'+i).value=v.toFixed(3);
  }
  document.getElementById('inp-amount').value=(fraud?Math.random()*3000+500:Math.random()*300+10).toFixed(2);
}

// ══ CHECK TRANSACTION → /api/predict ════════════════════════════
let gaugeInst=null;
async function checkTx(){
  const features={};
  for(let i=1;i<=28;i++) features[`V${i}`]=parseFloat(document.getElementById('v'+i).value)||0;
  features.amount=parseFloat(document.getElementById('inp-amount').value)||0;
  features.time  =parseFloat(document.getElementById('inp-time').value)||0;

  document.getElementById('check-loading').style.display='flex';
  document.getElementById('result-panel').classList.remove('show');

  let data;
  try{
    const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features})});
    data=await r.json();
  } catch(e){ alert('Ошибка сервера: '+e); return; }
  finally{ document.getElementById('check-loading').style.display='none'; }

  const prob=data.ensemble;
  const color=prob>=0.5?'var(--danger)':prob>=0.3?'var(--warn)':'var(--ok)';

  document.getElementById('res-meta').textContent=
    `transaction_id=${data.transaction_id}  prediction_id=${data.prediction_id}  alert_id=${data.alert_id??'—'}  threshold=${data.threshold}  → сохранено в SQLite`;

  document.getElementById('gauge-pct').textContent=Math.round(prob*100)+'%';
  document.getElementById('gauge-pct').style.color=color;
  if(gaugeInst) gaugeInst.destroy();
  gaugeInst=new Chart(document.getElementById('gauge'),{
    type:'doughnut',
    data:{datasets:[{data:[prob*100,100-prob*100],backgroundColor:[prob>=0.5?'#ef4444':prob>=0.3?'#f59e0b':'#10b981','#1e2533'],borderWidth:0,circumference:270,rotation:225}]},
    options:{cutout:'80%',plugins:{legend:{display:false},tooltip:{enabled:false}},animation:{duration:800}}
  });

  let vt,vs,vi,bc;
  if(prob>=0.9){vt='Критическое мошенничество';vs='Заблокировано автоматически. Передано в службу безопасности.';vi='🚫';bc='crit';}
  else if(prob>=0.7){vt='Высокий риск';vs='Заблокировано. Требуется расследование.';vi='⛔';bc='fraud';}
  else if(prob>=0.5){vt='Подозрительная транзакция';vs='Заблокировано. Рекомендуется верификация клиента.';vi='⚠️';bc='warn';}
  else if(prob>=0.3){vt='Незначительное отклонение';vs='Одобрено, мониторинг активен.';vi='👀';bc='warn';}
  else{vt='Легитимная транзакция';vs='Транзакция одобрена. Соответствует поведенческому профилю.';vi='✅';bc='ok';}

  document.getElementById('res-verdict').textContent=vt;
  document.getElementById('res-sub').textContent=vs;
  document.getElementById('res-icon').textContent=vi;
  const rb=document.getElementById('res-badge');
  rb.textContent=data.blocked?'ЗАБЛОКИРОВАНА':'ОДОБРЕНА';
  rb.className='badge '+(data.blocked?'block':'pass');

  function setBar(id,val,bg){
    document.getElementById('b-'+id).style.cssText=`width:${val*100}%;background:${val>0.5?'#ef4444':val>0.3?'#f59e0b':'#10b981'}`;
    document.getElementById('v-'+id).textContent=(val*100).toFixed(1)+'%';
    document.getElementById('v-'+id).style.color=val>0.5?'var(--danger)':val>0.3?'var(--warn)':'var(--ok)';
  }
  setBar('rf',data.rf); setBar('if',data['if']); setBar('lr',data.lr);

  document.getElementById('res-details').innerHTML=`
    <div><div class="card-label">АНСАМБЛЬ</div><div style="font-size:20px;font-weight:700;font-family:'JetBrains Mono',monospace;color:${color}">${(prob*100).toFixed(2)}%</div></div>
    <div><div class="card-label">ПОРОГ τ*</div><div style="font-size:20px;font-weight:700;font-family:'JetBrains Mono',monospace">${data.threshold}</div></div>
    <div><div class="card-label">СУММА</div><div style="font-size:20px;font-weight:700;font-family:'JetBrains Mono',monospace">${features.amount.toFixed(2)} EUR</div></div>
    <div><div class="card-label">TX_ID в БД</div><div style="font-size:20px;font-weight:700;font-family:'JetBrains Mono',monospace;color:var(--accent)">#${data.transaction_id}</div></div>
    <div><div class="card-label">РЕШЕНИЕ</div><span class="badge ${data.blocked?'block':'pass'}" style="font-size:13px;padding:5px 14px;margin-top:6px;display:inline-flex">${data.blocked?'БЛОКИРОВКА':'ОДОБРЕНО'}</span></div>
  `;
  document.getElementById('result-panel').classList.add('show');
  updateAlertBadge();
}

// ══ DASHBOARD ════════════════════════════════════════════════════
let pieCh=null;
async function loadDashboard(){
  const s=await fetch('/api/stats').then(r=>r.json());
  document.getElementById('d-total').textContent=s.total_transactions??0;
  document.getElementById('d-fraud').textContent=s.fraud_count??0;
  const tot=s.total_transactions||1;
  document.getElementById('d-pct').textContent=((s.fraud_count/tot)*100).toFixed(2)+'% от общего';
  document.getElementById('d-blocked').textContent=s.blocked_count??0;
  document.getElementById('d-alerts').textContent=s.open_alerts??0;

  if(pieCh) pieCh.destroy();
  pieCh=new Chart(document.getElementById('ch-pie'),{
    type:'doughnut',
    data:{labels:['Легитимные','Мошеннические'],
      datasets:[{data:[s.legit_count??0,s.fraud_count??0],
        backgroundColor:['rgba(16,185,129,.7)','rgba(239,68,68,.8)'],borderWidth:0}]},
    options:{responsive:true,cutout:'60%',plugins:{legend:{labels:{boxWidth:12,font:{size:11}}}}}
  });
}

// ══ LOG ══════════════════════════════════════════════════════════
async function loadLog(){
  const rows=await fetch('/api/log?limit=50').then(r=>r.json());
  document.getElementById('log-cnt').textContent=rows.length;
  document.getElementById('log-body').innerHTML=rows.map(r=>{
    const prob=r.fraud_probability??0;
    const color=prob>=0.5?'var(--danger)':prob>=0.3?'var(--warn)':'var(--ok)';
    return `<tr>
      <td style="font-family:'JetBrains Mono',monospace;color:var(--muted)">#${r.id}</td>
      <td style="font-family:'JetBrains Mono',monospace;font-size:11px">${r.created_at?.slice(11,19)??'—'}</td>
      <td style="font-family:'JetBrains Mono',monospace">${(r.amount??0).toFixed(2)}</td>
      <td style="font-family:'JetBrains Mono',monospace;color:${color}">${(prob*100).toFixed(2)}%</td>
      <td style="font-size:11px;color:var(--muted)">${r.model_name??'—'}</td>
      <td><span class="badge ${prob>=0.9?'crit':prob>=0.5?'fraud':prob>=0.3?'warn':'ok'}">${prob>=0.9?'CRITICAL':prob>=0.5?'HIGH':prob>=0.3?'MEDIUM':'LOW'}</span></td>
      <td><span class="badge ${r.is_blocked?'block':'pass'}">${r.is_blocked?'БЛОК':'OK'}</span></td>
    </tr>`;
  }).join('');
}

// ══ ALERTS ═══════════════════════════════════════════════════════
async function loadAlerts(){
  const alerts=await fetch('/api/alerts').then(r=>r.json());
  const list=document.getElementById('alerts-list');
  document.getElementById('alerts-empty').style.display=alerts.length?'none':'block';
  const icons={CRITICAL:'🔴',HIGH:'🟠',MEDIUM:'🟡',LOW:'🟢'};
  list.innerHTML=alerts.map(a=>`
    <div class="alert-item">
      <div class="alert-icon">${icons[a.alert_level]??'⚠'}</div>
      <div class="alert-body">
        <div class="alert-title">Транзакция #${a.transaction_id} — <span class="badge ${a.alert_level==='CRITICAL'?'crit':a.alert_level==='HIGH'?'fraud':'warn'}">${a.alert_level}</span></div>
        <div class="alert-meta">${a.message}</div>
      </div>
      <div style="display:flex;gap:8px">
        <button class="btn-sm danger" onclick="resolveAlert(${a.id})">Закрыть</button>
      </div>
    </div>
  `).join('');
  document.getElementById('alert-badge').textContent=alerts.length;
  document.getElementById('alert-badge').style.display=alerts.length?'inline':'none';
}
async function resolveAlert(id){
  await fetch('/api/alerts/'+id+'/resolve',{method:'POST'});
  loadAlerts(); updateAlertBadge();
}
async function updateAlertBadge(){
  const s=await fetch('/api/stats').then(r=>r.json());
  const n=s.open_alerts??0;
  document.getElementById('alert-badge').textContent=n;
  document.getElementById('alert-badge').style.display=n?'inline':'none';
  document.getElementById('d-alerts').textContent=n;
}

// ══ MODEL ════════════════════════════════════════════════════════
let cmCh=null,fiCh=null;
async function loadModel(){
  const m=await fetch('/api/model').then(r=>r.json());
  document.getElementById('m-thr').textContent=m.threshold;
  document.getElementById('m-auc').textContent=m.roc_auc.toFixed(4);

  const metrics=[['Accuracy',m.accuracy,'var(--text)'],['Precision',m.precision,'var(--accent)'],
    ['Recall',m.recall,'var(--ok)'],['F1-score',m.f1,'var(--warn)'],['ROC-AUC',m.roc_auc,'var(--accent2)']];
  document.getElementById('m-metrics').innerHTML=metrics.map(([n,v,c])=>`
    <div class="metric-row">
      <span style="color:var(--muted)">${n}</span>
      <div style="flex:1;margin:0 12px"><div class="progress-bar"><div class="progress-fill" style="width:${v*100}%;background:${c}"></div></div></div>
      <span style="font-family:'JetBrains Mono',monospace;font-weight:600;color:${c}">${v.toFixed(4)}</span>
    </div>`).join('');

  if(cmCh) cmCh.destroy();
  cmCh=new Chart(document.getElementById('ch-cm'),{
    type:'bar',
    data:{labels:['TN (верно норм.)','FP (ложн. блок)','FN (пропущено)','TP (поймано)'],
      datasets:[{data:[m.tn,m.fp,m.fn,m.tp],
        backgroundColor:['rgba(16,185,129,.6)','rgba(245,158,11,.6)','rgba(239,68,68,.6)','rgba(0,212,255,.6)'],borderRadius:4}]},
    options:{responsive:true,indexAxis:'y',plugins:{legend:{display:false}},
      scales:{x:{type:'logarithmic',ticks:{font:{size:10}}},y:{ticks:{font:{size:11}}}}}
  });

  const fi=Object.entries(m.feature_importance).sort((a,b)=>b[1]-a[1]);
  if(fiCh) fiCh.destroy();
  fiCh=new Chart(document.getElementById('ch-fi'),{
    type:'bar',
    data:{labels:fi.map(x=>x[0]),datasets:[{data:fi.map(x=>(x[1]*100).toFixed(2)),
      backgroundColor:'rgba(0,212,255,.6)',borderRadius:4}]},
    options:{responsive:true,indexAxis:'y',plugins:{legend:{display:false}},
      scales:{x:{ticks:{font:{size:10}}},y:{ticks:{font:{size:11}}}}}
  });

  // also fill dashboard metrics
  document.getElementById('d-metrics').innerHTML=metrics.map(([n,v,c])=>`
    <div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid var(--border);font-size:12px">
      <span style="color:var(--muted)">${n}</span>
      <span style="font-family:'JetBrains Mono',monospace;font-weight:600;color:${c}">${v.toFixed(4)}</span>
    </div>`).join('');
}

// ══ INIT ═════════════════════════════════════════════════════════
loadDashboard();
loadModel();
updateAlertBadge();
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return HTML


# ── Запуск ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  АнтиФрод ИАД-Система v1.0")
    print("  Инициализация базы данных...")
    init_db()
    print("  Загрузка ML-модели...")
    get_model()
    print("  Сервер запущен: http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=False, port=5000)