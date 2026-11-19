# MLF Churn Agents — мультиагентный прогноз оттока клиентов

Учебный проект **MLF-2026** (методичка `IIRSI/Project`, шаги 1–12): мультиагентная система
бинарной классификации для прогноза оттока клиентов телеком-оператора.

Пайплайн **DataAnalyst → ModelSelector → Validator → Critic → Editor** управляется
Supervisor'ом с адаптивным бюджетом итераций, использует RAG по базе из 1200 кейсов,
инструментальный вызов моделей (logistic regression, random forest, XGBoost, gradient
boosting), HITL, активное обучение и ablation-оценку восьми режимов.

---

## 1. Тема и данные

| Параметр | Значение |
|---|---|
| Тема | Прогноз оттока клиентов (churn prediction) |
| Тип задачи | табличная бинарная классификация |
| Датасет | `data/samples/churn.csv` |
| Объём | 5000 строк, 29 признаков + целевая `churn` |
| Доля оттока | 39,06 % |
| Признаки | демография, услуги, тариф, способ оплаты, срок обслуживания, суммарные расходы |

Датасет синтетический и детерминированный (`scripts/generate_data.py`, seed 42), поэтому
проект воспроизводится без внешних источников. При наличии Kaggle-датасета Telco Churn
его можно положить в `data/import/` и указать путь в интерфейсе или API.

---

## 2. Ключевые возможности

- **Мультиагентный пайплайн** из пяти агентов и Supervisor с адаптивным бюджетом,
  снимками состояния и откатом неудачных правок.
- **Tool calling через Pydantic-схемы**: `fit_logistic_regression`, `fit_random_forest`,
  `fit_tabular_xgboost`, `fit_gradient_boosting`; для временных рядов — `fit_sarima`,
  `fit_ets`, `fit_ts_xgboost`.
- **RAG**: BM25 + векторный поиск (FAISS / Qdrant / NumPy) + Reciprocal Rank Fusion;
  hashing-эмбеддинги работают без `sentence-transformers`.
- **LLM-провайдеры**: Mock (offline), Ollama, HuggingFace local, OpenAI-совместимый API,
  Anthropic; автоматический fallback и фиксированный seed.
- **FastAPI**: аутентификация JWT, роли `user` / `editor` / `admin`, синхронные и фоновые
  запуски, пакетный инференс, ансамбль моделей, HITL, активное обучение, админка.
- **Кэш результатов** в БД, Celery + Redis для фоновых задач и расписания.
- **Streamlit UI** из восьми страниц: прогноз, история, рассуждения, HITL, ablation,
  база знаний, админка, главная.
- **Ablation-оценка**: 8 режимов × доли данных × повторы, парные t-тест и тест Вилкоксона.
- **Тесты**: pytest + pytest-asyncio, покрытие backend ≥ 70 %.

---

## 3. Архитектура

```
                 ┌──────────────────────────────────────────────┐
  Streamlit UI   │  FastAPI (/predict, /tasks, /hitl, /admin,   │
  (8 страниц) ──▶│  /eval, /datasets, /auth, /health)           │
                 └───────────────┬──────────────────────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │  PipelineService       │── кэш (БД) ──┐
                     │  + JobRegistry         │              │
                     └───────────┬────────────┘              │
                                 │                           │
                     ┌───────────▼────────────┐              │
                     │      Supervisor        │◀─────────────┘
                     │ адаптивный бюджет,     │
                     │ snapshot / rollback    │
                     └───┬────┬────┬────┬─────┘
                         │    │    │    │
              ┌──────────▼┐ ┌─▼─────────▼┐ ┌────────▼───┐ ┌────────▼──┐
              │DataAnalyst│ │ModelSelector│ │ Validator  │ │  Critic   │
              └───────────┘ └─────┬───────┘ └────────────┘ └─────┬─────┘
                                  │ RAG                          │
                        ┌─────────▼─────────┐              ┌─────▼─────┐
                        │ HybridRetriever   │              │  Editor   │
                        │ BM25 + vector RRF │              │ правки /  │
                        └─────────┬─────────┘              │ откат     │
                                  │                        └───────────┘
                     ┌────────────▼─────────────┐
                     │ База знаний 1200 кейсов  │
                     │ + глоссарий 746 терминов │
                     └──────────────────────────┘
```

### Агенты

| Агент | Роль |
|---|---|
| **DataAnalyst** | профилирует таблицу: типы, пропуски, дисбаланс, корреляции |
| **ModelSelector** | формирует запрос к RAG, выбирает модель и гиперпараметры |
| **Validator** | проверяет метрики, переобучение и устойчивость выбора |
| **Critic** | выставляет оценку 0–10 и формирует замечания |
| **Editor** | корректирует гиперпараметры или откатывает правку |
| **Supervisor** | бюджет итераций, снимки, rollback, причины остановки |

Бюджет итераций: `None`/оценка < 4 → 3 итерации; < 7 → 2; ≥ 7 с замечаниями → 1;
≥ 7 без замечаний → 0. Все шаги пишутся в `reasoning_log` и в БД.

---

## 4. Быстрый старт (локально)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # Windows: copy .env.example .env
python -m scripts.bootstrap   # данные, глоссарий, база знаний, админ при необходимости

uvicorn backend.api.main:app --reload --port 8000
```

Второй терминал:

```bash
streamlit run frontend/streamlit_app/app.py
```

- API и Swagger: <http://localhost:8000/docs>
- UI: <http://localhost:8501>
- Проверка: <http://localhost:8000/health>

**Демонстрационные учётные данные:** `admin@example.com` / `Admin12345`
(создаётся автоматически при пустой таблице пользователей; смените пароль в продакшене).

Без Ollama система работает в режиме `LLM_PROVIDER=mock` — все сценарии воспроизводимы
офлайн. Для реальной LLM: `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`.

### Полезные команды

```bash
python -m scripts.generate_data              # пересоздать датасет
python -m scripts.generate_knowledge_base    # пересоздать 1200 кейсов
python -m scripts.import.add_glossary        # импорт глоссария
python -m scripts.import.create_admin        # создать администратора
python -m scripts.eval.run_eval              # полный ablation-прогон
python -m pytest --cov=backend --cov-report=term-missing
```

---

## 5. Docker

```bash
cp .env.example .env
docker compose up --build
```

Сервисы: `db` (PostgreSQL 16), `redis`, `qdrant`, `ollama` (профиль `llm`), `app`,
`worker`, `beat`, `streamlit`, `nginx`.

> В среде разработки проверена только валидация `docker compose config`; сборка
> образа не выполнялась, поскольку Docker daemon был недоступен.

- UI за nginx: <http://localhost:8080>
- API напрямую: <http://localhost:8000>
- LLM: `docker compose --profile llm up -d ollama`, затем
  `docker exec -it mfl-churn-ollama-1 ollama pull qwen2.5:7b-instruct`
  и `LLM_PROVIDER=ollama` в `.env`.

Перед продакшеном обязательно задайте `JWT_SECRET_KEY` длиной ≥ 32 символа и
`DEBUG=false` — конфигурация проверяет это при старте.

---

## 6. Основные переменные окружения

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `DATABASE_URL` | БД (SQLite/PostgreSQL) | `sqlite+aiosqlite:///./data/mfl.db` |
| `LLM_PROVIDER` | `mock` / `ollama` / `hf` / `api` | `mock` |
| `AGENT_ENGINE` | `auto` / `ollama` / `huggingface` / `mock` / `api` | `auto` |
| `VECTOR_BACKEND` | `faiss` / `qdrant` / `numpy` | `faiss` |
| `EMBEDDING_BACKEND` | `auto` / `sentence-transformers` / `hashing` | `auto` |
| `RAG_TOP_K`, `RAG_RRF_K` | выдача RAG и сглаживание RRF | 5, 60 |
| `CACHE_BACKEND` | `db` / `memory` | `db` |
| `WORKER_MODE` | `inline` / `celery` | `inline` |
| `CELERY_BROKER_URL` | брокер Celery | Redis DB 1 |
| `JWT_SECRET_KEY` | подпись токенов | тестовое значение |
| `AUTH_REQUIRED` | запрет анонимного доступа | `false` |
| `AUTO_BOOTSTRAP` | автозаполнение БД при старте | `true` |

Полный список — в `.env.example`.

---

## 7. API

| Метод и путь | Назначение |
|---|---|
| `POST /auth/register`, `/auth/login`, `GET /auth/me` | регистрация и JWT |
| `GET /healthz`, `GET /health` | живость и готовность |
| `GET /datasets`, `POST /datasets/upload` | список и загрузка датасетов |
| `POST /predict` | агентный прогноз (sync / async) |
| `POST /predict/batch` | инференс по сохранённому артефакту |
| `POST /predict/ensemble` | ансамбль моделей |
| `GET /tasks`, `/tasks/{id}`, `/report`, `/reasoning` | история и логи |
| `GET /hitl/pending`, `POST /hitl/{task_id}/resolve` | HITL |
| `GET/POST /hitl/active-learning/...` | активное обучение |
| `GET /admin/stats`, `/admin/cache`, `/admin/kb`, `/admin/glossary`, `/admin/llm/health` | админка |
| `GET /eval/modes`, `POST /eval/run`, `POST /eval/run/async`, `GET /eval/results` | ablation |

Пример:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"dataset_path":"samples/churn.csv","eval_mode":"full","force":true}'
```

---

## 8. Streamlit-интерфейс

1. **Главная** — состояние системы, объёмы базы знаний и глоссария, датасеты.
2. **Прогноз оттока** — выбор/загрузка датасета, режим ablation, порог, запуск и метрики.
3. **История задач** — фильтры, отчёты, рассуждения.
4. **Рассуждения агентов** — шаги, задержки, вход/выход каждого агента.
5. **HITL и активное обучение** — подтверждение решений и разметка неопределённых примеров.
6. **Ablation-оценка** — запуск сетки, прогресс фонового задания, парные сравнения.
7. **База знаний** — кейсы, RAG-статистика, глоссарий, переиндексация.
8. **Админ-панель** — статистика, кэш, здоровье LLM, конфигурация.

---

## 9. Ablation-режимы

| Режим | RAG | Critic | Editor | Смысл |
|---|---|---|---|---|
| `baseline` | — | — | — | только LLM-выбор модели |
| `kb_glossary` | — | — | — | + определения глоссария |
| `rag_bm25` | BM25 | — | — | лексический поиск кейсов |
| `rag_hybrid` | гибрид | — | — | BM25 + векторный поиск, RRF |
| `agents_only` | — | ✓ | ✓ | агентная проверка без KB |
| `rag_hybrid_critic` | гибрид | ✓ | — | RAG + судья |
| `rag_hybrid_editor` | гибрид | — | ✓ | RAG + коррекция |
| `full` | гибрид | ✓ | ✓ | полный пайплайн |

Запуск полного прогона:

```bash
python -m scripts.eval.run_eval --fractions 0.1 0.2 0.5 1.0 --repeats 1 --seed 42
```

Результаты: `data/artifacts/eval/eval_<run_id>.json|csv` и
`data/artifacts/report/eval_<run_id>_summary.md`. Сводка и выводы — в
[REPORT.md](REPORT.md).

---

## 10. Тесты

```bash
python -m pytest --cov=backend --cov-report=term-missing
```

`tests/conftest.py` поднимает изолированную временную БД и каталоги, заполняет её
админом, 40 терминами и 60 кейсами, поэтому тесты не зависят от локального состояния.
Покрытие backend — **71 %** (порог проекта 70 %). Отдельно проверяются метрики,
безопасность, RAG, инференс, Supervisor/Critic, API, Celery-задачи и eval-runner.

---

## 11. Структура проекта

```
backend/
  agents/        Supervisor и пять агентов
  api/           FastAPI, схемы, зависимости, роуты
  core/          конфигурация, модели, метрики, LLM-инструменты
  data/          генерация данных, KB, глоссарий, эмбеддинги
  db/            SQLAlchemy-модели и репозитории
  evaluation/    ablation-runner и статистика
  hitl/          активное обучение и обратная связь
  retrieval/     BM25, векторный индекс, гибридный RRF
  services/      pipeline, inference, ensemble, jobs, seed
  tabular/       препроцессинг, признаки, обучение
  timeseries/    SARIMA, ETS, XGBoost для рядов
  utils/         логирование, LLM-клиент, безопасность, обработка JSON
  worker/        Celery, задачи, постоянный event loop
frontend/streamlit_app/   app.py, common.py, 8 страниц в views/
scripts/         bootstrap, генерация, импорт, eval CLI
tests/           pytest-набор
infrastructure/  nginx.conf
Dockerfile, docker-compose.yml, .env.example
```

---

## 12. Безопасность

- Пароли хранятся как bcrypt-хеши, сила пароля проверяется при регистрации.
- JWT HS256 с обязательным секретом ≥ 32 символов при `DEBUG=false`.
- Пути к датасетам и артефактам ограничены каталогом `data/` проекта.
- Загрузка файлов: белый список расширений, лимит 64 МБ, санитизация имени.
- Роли: `user` — прогнозы, `editor` — HITL и знания, `admin` — кэш и управление.
- Для публичного развёртывания включите `AUTH_REQUIRED=true` и смените пароль админа.

---

## 13. Ограничения

- `Mock`-провайдер имитирует рассуждения и нужен для воспроизводимости; качество
  реальной LLM проверяется через Ollama/HuggingFace.
- При отсутствии `sentence-transformers` используются hashing-эмбеддинги — качество
  семантического поиска ниже, но пайплайн полностью работоспособен.
- SQLite подходит для демо и тестов; для нескольких воркеров используйте PostgreSQL
  (в Docker Compose он уже настроен).
- Временные ряды реализованы, но основной проверенный сценарий проекта — табличный.
