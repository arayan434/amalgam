# Amalgam

Amalgam — локальне ПЗ для багатоетапного AI-перекладу великих художніх текстів. Застосунок поєднує вебінтерфейс на **NiceGUI**, сховище **SQLite (WAL)**, уніфікований шлюз **LiteLLM**, фоновий планувальник **APScheduler**, пакетну обробку через **Batch API** та вбудований модуль контролю якості **AI-Супервізор**.

## Вимоги

- Python **3.11+**

## Встановлення

Створіть ізольоване віртуальне середовище та встановіть залежності:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

На Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Рекомендовано встановлювати зафіксовані версії з `requirements.lock`:

```bash
pip install -r requirements.lock
```

Альтернатива без lock-файлу (основні залежності та інструменти розробки):

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## Налаштування `.env` та безпека

Скопіюйте шаблон [`.env.example`](.env.example) у `.env` і заповніть потрібні значення:

```bash
cp .env.example .env
```

- **`APP_HOST` / `APP_PORT`** — за замовчуванням `127.0.0.1:8080` (лише локальний доступ).
- **`APP_AUTH_TOKEN`** — обов’язковий для не-loopback адрес `APP_HOST` (наприклад, `0.0.0.0` або IP у локальній мережі). Не залишайте мережевий інтерфейс відкритим без токена.
- **API-ключі LLM** (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_NIM_API_KEY`) — зберігаються в `.env` і маскуються в логах через `SecretStr`. Не комітьте реальний файл `.env`.
- **`SECONDARY_BACKUP_DIR`** — необов’язковий вторинний каталог або інший диск для дзеркалювання WAL-бекапів.
- **`WEEKLY_BACKUP_RETENTION_COUNT`** — кількість тижневих знімків БД у `data/backups/weekly/` (за замовчуванням `4`; `0` вимикає тижневі копії).
- **`BATCH_HTTP_TIMEOUT_SECONDS`** — таймаут HTTP-запитів Batch API у секундах (за замовчуванням `60`).

## Режими запуску

| Команда | Призначення |
| :--- | :--- |
| `python main.py` | Окреме десктопне вікно (`pywebview`) без браузера (підтримуються `--width` і `--height`, за замовчуванням `1280×860`). |
| `python main.py --serve` | Локальний Web UI із фоновим планувальником (додайте `--show`, щоб автоматично відкрити браузер). |
| `python main.py --tray` | Запуск у системному треї (`pystray` + NiceGUI у фоновому потоці) зі сповіщеннями AI-Супервізора. |
| `python main.py --init-only` | Лише ініціалізація БД, застосування міграцій і сидинг YAML-пресетів без запуску UI. |

У разі встановлення пакета через `pyproject.toml` також доступна точка входу `amalgam` (відповідає `main:main`).

## Резервні копії WAL і міграції БД

База даних SQLite працює в режимі **WAL** (`PRAGMA journal_mode=WAL;`, `foreign_keys=ON;`, `busy_timeout=15000`).

- **Міграції схеми:** версія відстежується через `PRAGMA user_version`. Перед виконанням міграції автоматично створюється атомарний pre-migration бекап (`sqlite3.Connection.backup()`) із перевіркою цілісності через `PRAGMA quick_check;`.
- **Основний і тижневий канали:** гарячі резервні копії зберігаються у `data/backups/` із ротацією (`BACKUP_RETENTION_COUNT`, за замовчуванням `5`), а тижневі копії — у `data/backups/weekly/` згідно з `WEEKLY_BACKUP_RETENTION_COUNT`.
- **Вторинний канал:** якщо задано `SECONDARY_BACKUP_DIR`, перевірений бекап дзеркалюється у вказаний каталог або на інший диск.
- **Ручний бекап та експорт:** копіювання і відновлення БД, а також експорт даних доступні з інтерфейсу програми та із системного трею.

## Тести, лінтер і перевірка типів

Запуск з активованим `.venv`:

```bash
pytest
ruff check .
mypy app main.py
```

Конфігурація інструментів міститься у [`pyproject.toml`](pyproject.toml).

## Ліцензія

Проєкт поширюється за ліцензією MIT — див. [`LICENSE`](LICENSE).
