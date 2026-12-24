"""HTTP API для обучения случайного леса на данных Wine."""

import pickle
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from flask import Flask, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from werkzeug.exceptions import HTTPException

from init_db import DB_PATH, init_db

app = Flask(__name__)
app.json.ensure_ascii = False
app.json.sort_keys = False
MODEL_PATH = Path(__file__).resolve().with_name("model.pkl")
INITIAL = "начальная"
BEST = "лучшая"
PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}


def get_db(read_only=False):
    """Режим ro исключает запись при чтении журнала. rw требует готовой БД."""
    mode = "ro" if read_only else "rw"
    db = sqlite3.connect(f"{DB_PATH.as_uri()}?mode={mode}", uri=True, timeout=60)
    db.row_factory = sqlite3.Row
    return db


def prepare_data(db):
    # Фиксированный порядок строк и random_state дают одинаковые тестовые объекты.
    rows = db.execute("""
        SELECT f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, target
        FROM history ORDER BY id
    """).fetchall()
    if len(rows) < 10:
        raise ValueError("Недостаточно данных в history для обучения.")
    X = np.asarray([row[:-1] for row in rows], dtype=float)
    y = np.asarray([row["target"] for row in rows], dtype=int)
    if not np.isfinite(X).all() or set(y) != {0, 1, 2}:
        raise ValueError("Проверьте значения признаков и наличие всех трёх классов Wine.")
    return train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)


def compute_metrics(y_true, y_pred):
    """При макро-усреднении каждый класс имеет одинаковый вес."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def save_model(model, name):
    """Заменяем рабочий файл только после успешной записи всего словаря."""
    temp = NamedTemporaryFile(dir=MODEL_PATH.parent, prefix=".model-",
                              suffix=".tmp", delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            pickle.dump({"model": model, "name": name}, temp)
        temp_path.replace(MODEL_PATH)
    finally:
        temp_path.unlink(missing_ok=True)


def insert_log(db, timestamp, name, status, metrics=None):
    # При ошибке четыре значения None превращаются в SQL NULL.
    metrics = metrics or {}
    db.execute("""
        INSERT INTO training_logs
            (timestamp, model_name, status, accuracy, precision, recall, f1)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (timestamp, name, status, metrics.get("accuracy"), metrics.get("precision"),
          metrics.get("recall"), metrics.get("f1")))


def train_initial(db):
    X_train, X_test, y_train, y_test = prepare_data(db)
    model = RandomForestClassifier(n_estimators=10, max_depth=2, random_state=42)
    model.fit(X_train, y_train)
    metrics = compute_metrics(y_test, model.predict(X_test))
    save_model(model, INITIAL)
    return {
        "status": "success", "model_name": INITIAL,
        "train_size": len(X_train), "test_size": len(X_test), "metrics": metrics,
    }


def tune_model(db):
    X_train, X_test, y_train, y_test = prepare_data(db)
    # Кросс-валидация выполняется только на обучающей части.
    search = GridSearchCV(RandomForestClassifier(random_state=42), PARAM_GRID,
                          cv=5, scoring="accuracy", n_jobs=2, error_score="raise")
    search.fit(X_train, y_train)
    best = search.best_estimator_
    metrics = compute_metrics(y_test, best.predict(X_test))

    # Даже при повторном подборе сравниваем с начальной моделью из журнала.
    row = db.execute("""
        SELECT accuracy, precision, recall, f1 FROM training_logs
        WHERE model_name = ? AND status = ? ORDER BY id DESC LIMIT 1
    """, (INITIAL, "success")).fetchone()
    if row is None or row["accuracy"] is None:
        raise ValueError("Нет успешного начального обучения. Сначала выполните POST /api/train.")

    improved = metrics["accuracy"] > row["accuracy"]
    if improved:
        save_model(best, BEST)
    return {
        "status": "success" if improved else "worse", "model_name": BEST,
        "best_params": search.best_params_, "best_metrics": metrics,
        "initial_metrics": dict(row), "improved": improved,
    }


def run_training(name):
    """Выполняет один запуск и записывает его результат в журнал."""
    with closing(get_db()) as db, db:
        # Блокируем конкурирующую запись до проверки, чтобы два одновременных
        # POST /api/train не создали две начальные модели. Чтение доступно.
        db.execute("BEGIN IMMEDIATE")
        if name == INITIAL and db.execute(
            "SELECT 1 FROM training_logs WHERE model_name = ? LIMIT 1", (INITIAL,)
        ).fetchone():
            return jsonify(status="error", message="Запись «начальная» уже есть в журнале."), 409

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            result = train_initial(db) if name == INITIAL else tune_model(db)
        except Exception as exc:
            # Выходим из транзакции штатно, чтобы запись об ошибке сохранилась.
            insert_log(db, timestamp, name, "error")
            return jsonify(status="error", message=str(exc)), 500

        metrics = result["metrics"] if name == INITIAL else result["best_metrics"]
        insert_log(db, timestamp, name, result["status"], metrics)
        return jsonify(result)


@app.post("/api/train")
def api_train():
    return run_training(INITIAL)


@app.post("/api/tune")
def api_tune():
    return run_training(BEST)


@app.get("/api/training_logs")
def api_training_logs():
    with closing(get_db(read_only=True)) as db:
        rows = db.execute("""
            SELECT id, timestamp, model_name, status, accuracy, precision, recall, f1
            FROM training_logs ORDER BY id DESC LIMIT ?
        """, (20,)).fetchall()
    return jsonify([dict(row) for row in rows])


@app.errorhandler(sqlite3.Error)
def database_error(exc):
    return jsonify(status="error", message=f"Ошибка SQLite: {exc}"), 500


@app.errorhandler(HTTPException)
def http_error(exc):
    # Flask по умолчанию формирует HTML для неизвестного адреса или метода.
    response = exc.get_response()
    response.data = app.json.dumps({"status": "error", "message": exc.description})
    response.content_type = "application/json"
    return response


if __name__ == "__main__":
    if not DB_PATH.exists():
        init_db(DB_PATH)
    app.run(host="127.0.0.1", port=5000, debug=False)
