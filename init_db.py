"""Создание wine.db и загрузка Wine без удаления предыдущих запусков."""

import sqlite3
from contextlib import closing
from pathlib import Path

from sklearn.datasets import load_wine

DB_PATH = Path(__file__).resolve().with_name("wine.db")


def init_db(path=DB_PATH):
    """Создаёт две таблицы и заполняет пустую history. Возвращает число строк."""
    with closing(sqlite3.connect(path)) as db, db:
        # Одна транзакция защищает от двойной загрузки при одновременном запуске.
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                f1 REAL NOT NULL, f2 REAL NOT NULL, f3 REAL NOT NULL,
                f4 REAL NOT NULL, f5 REAL NOT NULL, f6 REAL NOT NULL,
                f7 REAL NOT NULL, f8 REAL NOT NULL, f9 REAL NOT NULL,
                f10 REAL NOT NULL, f11 REAL NOT NULL, f12 REAL NOT NULL,
                f13 REAL NOT NULL,
                target INTEGER NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS training_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_name TEXT NOT NULL,
                status TEXT NOT NULL,
                accuracy REAL, precision REAL, recall REAL, f1 REAL
            )
        """)
        if not db.execute("SELECT 1 FROM history LIMIT 1").fetchone():
            # f1...f13 идут в исходном порядке load_wine().feature_names.
            X, y = load_wine(return_X_y=True)
            rows = [(*map(float, x), int(label)) for x, label in zip(X, y)]
            db.executemany("""
                INSERT INTO history
                    (f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, target)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)
        return db.execute("SELECT COUNT(*) FROM history").fetchone()[0]


if __name__ == "__main__":
    print(f"База готова. Записей в history — {init_db()}.")
