"""Демонстрация трёх HTTP-запросов к работающему серверу."""

import json
import sys

import requests

BASE_URL = "http://127.0.0.1:5000"


def show(method, path):
    """Печатает код HTTP и полный JSON, в том числе при ответе с ошибкой."""
    print(f"\n{method} {path}", flush=True)
    response = requests.request(method, BASE_URL + path, timeout=(5, 300))
    print(f"HTTP {response.status_code}")
    print(json.dumps(response.json(), ensure_ascii=False, indent=2))
    return response.status_code


def main():
    try:
        # При повторной демонстрации код 409 ожидаем. Подбор разрешён снова.
        train = show("POST", "/api/train")
        tune = show("POST", "/api/tune") if train in (200, 409) else None
        logs = show("GET", "/api/training_logs")
        return 0 if tune == logs == 200 else 1
    except requests.ConnectionError:
        print("Сервер недоступен. Запустите run.bat или python app.py.")
    except requests.Timeout:
        print("Истекло время ожидания. Проверьте журнал на сервере.")
    except requests.RequestException as exc:
        print(f"Ошибка при выполнении запроса: {exc}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
