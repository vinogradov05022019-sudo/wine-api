"""Проверки на временной базе. Рабочие wine.db и model.pkl не затрагиваются."""

import pickle
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from sklearn.ensemble import RandomForestClassifier

import app
from init_db import init_db


class WineApiTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = folder / "wine.db"
        self.model = folder / "model.pkl"
        self.enterContext(patch.multiple(app, DB_PATH=self.db, MODEL_PATH=self.model))
        self.client = app.app.test_client()
        self.assertEqual(init_db(self.db), 178)

    def logs(self):
        response = self.client.get("/api/training_logs")
        self.assertEqual(response.status_code, 200)
        return response.get_json()

    def check_error(self, name):
        row = self.logs()[0]
        self.assertEqual((row["model_name"], row["status"]), (name, "error"))
        self.assertTrue(row["timestamp"])
        for key in ("accuracy", "precision", "recall", "f1"):
            self.assertIsNone(row[key])

    def test_initial_and_restart(self):
        self.assertEqual(self.logs(), [])
        result = self.client.post("/api/train").get_json()
        self.assertEqual((result["train_size"], result["test_size"]), (133, 45))
        payload = pickle.loads(self.model.read_bytes())
        self.assertEqual(set(payload), {"name", "model"})
        self.assertEqual(payload["name"], "начальная")
        self.assertIsInstance(payload["model"], RandomForestClassifier)
        self.assertEqual(init_db(self.db), 178)
        self.assertEqual(self.client.post("/api/train").status_code, 409)
        self.assertEqual(len(self.logs()), 1)
        for key, value in result["metrics"].items():
            self.assertEqual(value, self.logs()[0][key])

    def test_concurrent_train(self):
        def train(_):
            with app.app.test_client() as client:
                return client.post("/api/train").status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(train, range(2))), [200, 409])
        self.assertEqual(len(self.logs()), 1)

    def test_tune_and_repeat(self):
        initial = self.client.post("/api/train").get_json()["metrics"]
        # Одна комбинация ускоряет проверку повторных запросов.
        with patch.object(app, "PARAM_GRID", {"n_estimators": [100]}):
            for _ in range(2):
                result = self.client.post("/api/tune").get_json()
                self.assertEqual(result["initial_metrics"], initial)
                self.assertGreater(result["best_metrics"]["accuracy"], initial["accuracy"])
                self.assertTrue(result["improved"])
                self.assertEqual(result["status"], "success")
                self.assertEqual(pickle.loads(self.model.read_bytes())["name"], "лучшая")
        self.assertEqual(len(self.logs()), 3)

    def test_equal_accuracy_keeps_file(self):
        initial = self.client.post("/api/train").get_json()["metrics"]
        before = self.model.read_bytes(), self.model.stat().st_mtime_ns
        # Повторяем параметры начального леса для точного равенства accuracy.
        with patch.object(app, "PARAM_GRID", {"n_estimators": [10], "max_depth": [2]}):
            result = self.client.post("/api/tune").get_json()
        self.assertEqual(result["best_metrics"], initial)
        self.assertFalse(result["improved"])
        self.assertEqual(result["status"], "worse")
        self.assertEqual(self.logs()[0]["status"], "worse")
        self.assertEqual(before, (self.model.read_bytes(), self.model.stat().st_mtime_ns))

    def test_tune_without_initial(self):
        with patch.object(app, "PARAM_GRID", {"n_estimators": [5]}):
            response = self.client.post("/api/tune")
        self.assertEqual(response.status_code, 500)
        self.assertIn("/api/train", response.get_json()["message"])
        self.check_error("лучшая")
        self.assertFalse(self.model.exists())

    def test_no_history(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM history")
        self.assertEqual(self.client.post("/api/train").status_code, 500)
        self.check_error("начальная")
        self.assertEqual(self.client.post("/api/train").status_code, 409)
        self.assertEqual(len(self.logs()), 1)

    def test_failed_save(self):
        self.client.post("/api/train")
        before = self.model.read_bytes()
        with patch.object(app, "PARAM_GRID", {"n_estimators": [100]}), \
                patch("app.pickle.dump", side_effect=OSError("Ошибка записи")):
            response = self.client.post("/api/tune")
        self.assertEqual(response.status_code, 500)
        self.check_error("лучшая")
        self.assertEqual(before, self.model.read_bytes())
        self.assertFalse(list(self.db.parent.glob(".model-*.tmp")))

    def test_read_only_and_limit(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            for _ in range(22):
                app.insert_log(db, "2026-01-01 10:00:00", "лучшая", "error")
        before = self.db.read_bytes()
        self.assertEqual([row["id"] for row in self.logs()], list(range(22, 2, -1)))
        self.assertEqual(before, self.db.read_bytes())

    def test_http_errors_are_json(self):
        for path, code in [("/api/train", 405), ("/missing", 404)]:
            response = self.client.get(path)
            self.assertEqual(response.status_code, code)
            self.assertEqual(response.get_json()["status"], "error")


if __name__ == "__main__":
    unittest.main()
