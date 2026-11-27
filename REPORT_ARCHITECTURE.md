 # MLF Churn Agents — как устроен проект и код

Этот отчёт описывает систему с трёх точек зрения:

1. **Что она делает** — какие задачи решает и что получает пользователь.
2. **Как это устроено** — из каких слоёв, агентов и сервисов состоит система и как
   они связаны.
3. **Что и где менять** — какие файлы отвечают за конкретное поведение, метрику,
   режим или ошибку.

Отчёт не заменяет `README.md` (краткая инструкция) и `REPORT.md` (результаты
ablation-эксперимента): здесь собран именно «разбор архитектуры и кода».

---

## Содержание

1. [Что делает проект](#1-что-делает-проект)
2. [Как работает система](#2-как-работает-система)
   - [2.1. Подъём стека](#21-подъём-стека)
   - [2.2. Путь запроса целиком](#22-путь-запроса-целиком)
   - [2.3. Восемь режимов ablation](#23-восемь-режимов-ablation)
   - [2.4. Агентный цикл Supervisor](#24-агентный-цикл-supervisor)
   - [2.5. Агенты](#25-агенты)
   - [2.6. Tool calling](#26-tool-calling)
   - [2.7. RAG](#27-rag)
   - [2.8. LLM-провайдеры и fallback](#28-llm-провайдеры-и-fallback)
   - [2.9. Журналы: reasoning_logs и llm_calls](#29-журналы-reasoning_logs-и-llm_calls)
   - [2.10. HITL и активное обучение](#210-hitl-и-активное-обучение)
   - [2.11. Ablation-оценка](#211-ablation-оценка)
   - [2.12. Кэш, фоновые задания и Celery](#212-кэш-фоновые-задания-и-celery)
   - [2.13. Ошибки, статусы, таймауты](#213-ошибки-статусы-таймауты)
3. [Технологии](#3-технологии)
4. [Структура репозитория](#4-структура-репозитория)
5. [Связи «логика → файл → технология → результат»](#5-связи-логика--файл--технология--результат)
6. [Полный путь запроса `POST /predict`](#6-полный-путь-запроса-post-predict)
7. [Что менять, чтобы изменить поведение](#7-что-менять-чтобы-изменить-поведение)
8. [Запуск и проверка](#8-запуск-и-проверка)
9. [Резюме одной фразой](#9-резюме-одной-фразой)

---

## 1. Что делает проект

**MLF Churn Agents** — учебная мультиагентная система прогноза оттока клиентов
телеком-оператора. На вход подаётся таблица с признаками клиентов (29 колонок),
на выходе — предсказанная вероятность оттока, метрики качества и полный протокол
того, как система пришла к выбранной модели.

Проект закрывает полный цикл MLF-2026:

| Этап | Что делает система |
|---|---|
| Данные | генерирует синтетический датасет `data/samples/churn.csv` (5000 строк, seed 42) |
| Анализ | профилирует таблицу: типы, пропуски, дисбаланс, корреляции, отпечаток датасета |
| Выбор модели | через tool calling выбирает один из 4 алгоритмов и гиперпараметры |
| RAG | ищет похожие кейсы в базе знаний (BM25 + векторный поиск + RRF) |
| Проверка | Validator и Critic проверяют метрики, переобучение и устойчивость |
| Коррекция | Editor меняет параметры или порог, Supervisor откатывает неудачные правки |
| Объяснение | пишет `reasoning_log` по каждому шагу и отчёт по задаче |
| Контроль человека | при низком качестве создаёт HITL-запрос; собирает неопределённые примеры |
| Оценка | запускает ablation по 8 режимам × долям данных × повторам с парными тестами |
| Доставка | FastAPI + JWT + Streamlit (8 страниц) + Celery + Docker Compose |

Ключевое методическое ограничение соблюдено: **нет LangChain, LangGraph и CrewAI**.
Оркестрация агентов, tool calling, RAG, промпты, парсинг ответов LLM, fallback и
retry написаны вручную.

Основной сценарий — табличная бинарная классификация. Дополнительно реализован
модуль временных рядов (SARIMA, ETS, XGBoost на лагах), но он не является основным
проверенным путём.

---

## 2. Как работает система

### 2.1. Подъём стека

Локально система поднимается из двух процессов:

```bash
python -m scripts.bootstrap          # данные, глоссарий, KB, администратор
uvicorn backend.api.main:app --port 8000
streamlit run frontend/streamlit_app/app.py
```

`scripts/bootstrap.py` выполняет пять шагов: создаёт каталоги, генерирует датасет,
заполняет глоссарий и базу знаний, создаёт администратора, печатает итоговую сводку.
Все операции идемпотентны — повторный запуск не дублирует данные.

При старте FastAPI (`backend/api/main.py`) lifespan выполняет:

1. `init_db()` — `Base.metadata.create_all` (SQLite локально, PostgreSQL в Docker);
2. `ensure_seed_data()` — если `AUTO_BOOTSTRAP=true` и окружение `local/dev/test`;
3. при остановке — `dispose_db()`.

В Docker Compose поднимаются девять сервисов:

| Сервис | Образ / команда | Роль |
|---|---|---|
| `db` | `postgres:16-alpine` | основная БД |
| `redis` | `redis:7-alpine` | брокер Celery, результаты задач, кэш |
| `qdrant` | `qdrant/qdrant:v1.12.5` | векторный индекс RAG |
| `ollama` | `ollama/ollama` (профиль `llm`) | локальная LLM |
| `app` | `uvicorn backend.api.main:app` | HTTP API |
| `worker` | `celery -Q forecast,eval,maintenance` | фоновые прогнозы, ablation, обслуживание |
| `beat` | `celery beat` | расписание обслуживания |
| `streamlit` | `streamlit run ...` | UI |
| `nginx` | прокси | единая точка входа: `/` → UI, `/api/` → API |

Nginx проксирует `/api/` в FastAPI, `/` — в Streamlit, отдельно пробрасывает
WebSocket `/_stcore/stream` и `/docs`.

### 2.2. Путь запроса целиком

```
Streamlit / curl
      │  POST /predict
      ▼
FastAPI route (backend/api/routes/predict.py)
      │  ForecastRequest → PipelineParams
      ▼
PipelineService.create_task
      │  resolve_dataset_path → cache_key (SHA-256)
      ├── кэш найден ──► _restore_cached → новый task_id, status=completed
      │
      ▼
PipelineService.execute
      │
      ▼
Supervisor.run
      │
      ├─ DataAnalyst ──► профиль + fingerprint + PreparedDataset
      │
      ├─ ModelSelector ──► RAG (BM25+vector+RRF) + глоссарий
      │                    └─ LLM tool call → ToolRegistry → обучение модели
      │
      ├─ Validator ──► формальные проверки (без LLM)
      │
      ├─ Critic ──► LLM-судья, оценка 0–10 и замечания
      │
      ├─ Editor ──► правки параметров/порога (или откат)
      │
      └─ Supervisor ──► бюджет, snapshot/rollback, HITL, final_report
      │
      ▼
ForecastTask в БД + reasoning_logs + llm_calls
      │
      ├─ completed ──► кэш результата, активное обучение
      └─ waiting_for_human ──► HITLRequest
      │
      ▼
ForecastResponse: report + state summary + reasoning_log + rag_context
```

### 2.3. Восемь режимов ablation

Режим задаёт, какие части пайплайна включены. Конфигурация хранится в
`backend/core/constants.py` (`EVAL_MODES`), применяется в
`backend/services/pipeline.py` (`apply_eval_mode`), а флаги живут в `ForecastState`:
`use_kb`, `retrieval_mode`, `use_glossary`, `use_critic`, `use_editor`.

| Режим | KB / RAG | Глоссарий | Validator | Critic | Editor | Смысл |
|---|---|:---:|:---:|:---:|:---:|---|
| `baseline` | — | ✓* | ✓ | — | — | только LLM-выбор модели |
| `kb_glossary` | — | ✓ | ✓ | — | — | + определения терминов |
| `rag_bm25` | BM25 | ✓ | ✓ | — | — | лексический поиск кейсов |
| `rag_hybrid` | гибрид | ✓ | ✓ | — | — | BM25 + вектор + RRF |
| `agents_only` | — | ✓* | ✓ | ✓ | ✓ | агентная проверка без KB |
| `rag_hybrid_critic` | гибрид | ✓ | ✓ | ✓ | — | RAG + судья |
| `rag_hybrid_editor` | гибрид | ✓ | ✓ | — | ✓ | RAG + коррекция |
| `full` | гибрид | ✓ | ✓ | ✓ | ✓ | полный пайплайн |

\* Тонкость: в словаре `baseline` и `agents_only` не задают ключ `use_glossary`.
`apply_eval_mode` использует `config.get("use_glossary", True)`, поэтому глоссарий
фактически включается и в этих режимах. Именно поэтому `baseline` и `kb_glossary`
дают одинаковые метрики в артефактах ablation.

Вторая тонкость: `_compute_final` в Supervisor считает отсутствие оценки Critic
(`critic_score is None`) успехом, если Validator не нашёл критичных проблем.
Поэтому в режиме `rag_hybrid_editor` (Critic выключен, Editor включён) после
первичного выбора модели цикл завершается как `converged`, и Editor не
запускается. Режим фактически эквивалентен `rag_hybrid`. Это видно по одинаковым
строкам в результатах `REPORT.md`.

### 2.4. Агентный цикл Supervisor

Supervisor — единственный компонент, который знает порядок шагов и принимает
решение «продолжать или остановиться». Файл: `backend/agents/supervisor.py`.

#### Последовательность

```
run()
 ├─ status=running, сброс полей прошлого запуска
 ├─ DataAnalyst.run()
 ├─ ModelSelector.run()          ← первичный выбор
 ├─ Validator.run()
 ├─ Critic.run()                 ← только если use_critic
 ├─ initial_score = critic_score
 ├─ remember_best()
 │
 ├─ critic_failed?               → finalize(converged=False)
 ├─ critic и editor выключены?   → finalize("agents_disabled")
 ├─ compute_final()?             → finalize("converged")
 ├─ editor выключен?             → finalize("max_iterations")
 ├─ budget = adaptive_budget()
 │
 └─ цикл до budget раз:
      snapshot = snapshot(state)
      Editor.run()
      если editor_changed == False → stop("no_change")
      ModelSelector.run()
      Validator.run()
      Critic.run() (если включён)
      если critic_failed → stop("critic_failed")
      если не улучшилось → restore(snapshot), rollback_regression
      remember_best()
      если compute_final() → converged
```

#### Адаптивный бюджет

| Оценка Critic | Бюджет |
|---|---:|
| `None` или `< 4.0` | 3 |
| `4.0 … 6.99` | 2 |
| `≥ 7.0`, есть замечания или Validator не пройден | 1 |
| `≥ 7.0`, замечаний нет | 0 |

Константы: `ADAPTIVE_BUDGET_LOW = 4.0`, `ADAPTIVE_BUDGET_MID = 7.0`,
`MAX_PIPELINE_ITERATIONS = 3`, `CRITIC_PASS_THRESHOLD = 7.0`.

#### Функция качества

Улучшение считается не по одной метрике, а по составной функции:

- классификация: `10 × (0.7 × F1 + 0.3 × ROC-AUC) + critic_score`;
- регрессия / временные ряды: `−MAE / 100 + critic_score`;
- если Validator не пройден: `−2.5`.

Правка Editor принимается только если `quality` строго выросла и валидность не
ухудшилась. Иначе состояние восстанавливается из snapshot, а задача получает
`editor_rolled_back = true` и `stopped_reason = "rollback_regression"`.

Отдельно Supervisor хранит **лучший результат** (`best_result`) за весь запуск и
перед финализацией восстанавливает именно его, даже если последняя итерация была
неудачной.

#### Причины остановки

| `stopped_reason` | Когда возникает |
|---|---|
| `converged` | Critic ≥ 7 и Validator пройден, либо бюджет 0 |
| `agents_disabled` | `use_critic=false` и `use_editor=false` |
| `max_iterations` | бюджет исчерпан, качество не достигнуто |
| `no_change` | Editor не предложил изменений |
| `rollback_regression` | правка ухудшила качество и откатилась |
| `critic_failed` | Critic вернул невалидный JSON / упал |
| `error` | исключение в пайплайне |
| `hitl_accept`, `hitl_resolved` | завершение после решения человека |

### 2.5. Агенты

| Агент | Файл | Вход | Выход / побочный эффект |
|---|---|---|---|
| **DataAnalyst** | `backend/agents/data_analyst.py` | путь к датасету, target, task_type | `DatasetSummary`, `PreparedDataset` на диске, fingerprint, diagnostics |
| **ModelSelector** | `backend/agents/model_selector.py` | профиль, RAG-кейсы, глоссарий | tool call, обученная модель, метрики, `model_path`, `predictions_path` |
| **Validator** | `backend/agents/validator.py` | метрики обучения | `validation_passed`, список `validation_issues`, диагностика |
| **Critic** | `backend/agents/critic.py` | отчёт, метрики, замечания Validator | оценка 0–10, подоценки, `suggestions`, `action` |
| **Editor** | `backend/agents/editor.py` | замечания Critic и Validator | новые параметры/порог либо отсутствие изменений |
| **Supervisor** | `backend/agents/supervisor.py` | состояние всех шагов | бюджет, итерации, rollback, HITL, финальный отчёт |

Все агенты наследуются от `BaseAgent` (`backend/agents/base.py`), который:

- создаёт span-id и пишет шаг в `reasoning_logs` через `ReasoningTracer`;
- замеряет latency;
- разрешает LLM-движок из `AGENT_ENGINE` (`auto/ollama/huggingface/mock/api`);
- вызывает LLM через `LLMManager` с retry (до 3 попыток).

Важно: **Validator не использует LLM** — это чистый Python. LLM нужна только
ModelSelector, Critic и (опционально) Editor.

#### DataAnalyst

Для табличных данных:

1. читает CSV/XLSX/Parquet/JSON (`backend/tabular/preprocessing.py`);
2. определяет целевую колонку по списку кандидатов (`churn`, `target`, `label`, …);
3. определяет тип задачи (бинарная/многоклассовая классификация или регрессия);
4. удаляет ID-подобные колонки;
5. строит `ColumnTransformer`: числовые — медиана + масштабирование, категориальные —
   most-frequent + one-hot;
6. делит на train/test (stratify для классификации);
7. сохраняет `PreparedDataset` и считает fingerprint размером 160 чисел;
8. формирует сводку: строки, признаки, доля пропусков, баланс классов, топ-корреляции.

Для временных рядов дополнительно считаются ADF-тест, STL-разложение и сезонность.

#### ModelSelector

Самый «умный» агент. Порядок работы:

1. если `use_kb` — строит текстовый запрос из профиля датасета и вызывает
   `retrieval_service.search(...)`; ошибка RAG не ломает пайплайн (возвращается `[]`);
2. если `use_glossary` — добавляет в промпт до 8 определений из глоссария;
3. формирует промпт со строгой инструкцией вернуть JSON tool call;
4. делает до 3 попыток LLM; при ошибке валидации возвращает LLM текст ошибки и
   просит исправить;
5. проверяет имя инструмента по белому списку, аргументы — через Pydantic;
6. переопределяет параметры, предложенные Editor, если поля совпадают;
7. выполняет инструмент через `ToolRegistry.execute` в `asyncio.to_thread`;
8. при ошибке обучения выбирает fallback-инструмент;
9. записывает `model_type`, `model_params`, метрики, важности признаков, порог.

Если LLM недоступна или вернула мусор, используется детерминированное правило
`_default_tool` — пайплайн остаётся работоспособным.

#### Validator

Проверки классификации:

- длина предсказаний совпадает с тестом, нет NaN;
- вероятности в `[0, 1]`;
- F1 < 0.5 → предупреждение;
- ROC-AUC < 0.6 → предупреждение;
- выигрыш от подбора порога > 0.08 → рекомендация изменить порог;
- дисбаланс классов и recall < 0.5 → предупреждение;
- `overfit_gap > 0.2` → предупреждение о переобучении.

Проверки временных рядов: длина, NaN, отрицательные значения, обязательная MAE,
Ljung-Box (автокорреляция остатков), Shapiro (нормальность остатков).

Критичные проблемы выставляют `validation_passed = false`; предупреждения
попадают в `validation_issues`, но не блокируют финализацию.

#### Critic

- few-shot промпт: универсальные правила + доменные (churn) + отдельные для
  табличных задач и временных рядов;
- требует строгий JSON: `score`, `quality`, `robustness`, `interpretability`,
  `reasoning`, `suggestions`, `action`;
- извлекает JSON устойчиво: сначала ищет сбалансированные `{...}`, затем regex;
- при полном провале ставит `critic_failed = true` и **не подставляет оценку** —
  это осознанное решение, чтобы не выдавать недостоверный вердикт за настоящий;
- `passed = score ≥ 7.0 and validation_passed`;
- итоговая оценка ограничивается диапазоном 0–10.

#### Editor

- температура LLM 0.3 (ниже, чем у остальных);
- если `critic_failed` — ничего не делает;
- при HITL-действиях `change_model` / `change_threshold` применяет решение человека;
- если замечаний нет — не меняет модель;
- с реальной LLM (не `mock`) может предложить правку через LLM;
- детерминированные правила:
  - переобучение → уменьшить сложность модели;
  - `threshold_analysis` → изменить порог;
  - recall < 0.5 → снизить порог;
  - precision < 0.45 → повысить порог;
  - Ljung-Box → перейти на SARIMA;
  - слабое качество на таблице → выбрать модель, подсказанную RAG;
- фильтрует переопределения по допустимым полям инструмента;
- пишет `editor_notes`, выставляет `editor_changed`.

### 2.6. Tool calling

Инструменты описаны Pydantic-моделями в `backend/core/llm/tools.py`. LLM не
генерирует Python-код — она возвращает имя инструмента и JSON аргументов.

| Инструмент | Задача | Аргументы (основные) |
|---|---|---|
| `fit_logistic_regression` | табличная классификация | `C`, `class_weight`, `max_iter` |
| `fit_random_forest` | табличная классификация | `n_estimators`, `max_depth`, `min_samples_leaf` |
| `fit_tabular_xgboost` | табличная классификация | `n_estimators`, `max_depth`, `learning_rate`, `subsample` |
| `fit_gradient_boosting` | табличная классификация | `n_estimators`, `learning_rate`, `max_depth` |
| `fit_sarima` | временные ряды | `order`, `seasonal_order` |
| `fit_ets` | временные ряды | `trend`, `seasonal`, `seasonal_periods` |
| `fit_ts_xgboost` | временные ряды | `lags`, `n_estimators`, `max_depth` |

`ToolRegistry`:

- `available(task_type, problem_type)` — какие инструменты доступны;
- `schemas(...)` — JSON Schema для LLM;
- `prompt_catalog(...)` — текстовый каталог для промпта;
- `execute(name, args, context)` — валидирует аргументы и запускает обучение в
  отдельном потоке.

Обучение (`backend/tabular/training.py`):

- подбирает порог по validation-части;
- при дисбалансе автоматически включает `scale_pos_weight`;
- считает метрики на тесте и на train, сохраняет `overfit_gap`;
- сохраняет artifact через joblib вместе с препроцессором;
- пишет `predictions.csv` с `y_true`, `y_pred`, `y_proba`.

Асинхронная обёртка `asyncio.to_thread` важна: обучение XGBoost не блокирует
event loop FastAPI, пока другие запросы обслуживаются.

### 2.7. RAG

Компоненты:

| Компонент | Файл | Роль |
|---|---|---|
| `HybridRetriever` | `backend/retrieval/hybrid_retriever.py` | BM25 + вектор + RRF |
| `BM25Index` | `backend/retrieval/bm25_index.py` | лексический поиск по описаниям кейсов |
| `VectorIndex` | `backend/retrieval/vector_index.py` | FAISS / Qdrant / NumPy |
| `RetrievalService` | `backend/retrieval/service.py` | ленивая сборка индексов, кэш в процессе |
| `EmbeddingModel` | `backend/data/embeddings.py` | sentence-transformers или hashing |
| `DatasetEmbedder` | `backend/data/embeddings.py` | StandardScaler + PCA до 128 чисел |

Схема поиска:

1. **BM25** ищет по тексту кейса: описание задачи, модель, метрики.
2. **Векторный поиск** ищет по эмбеддингу описания и/или PCA-отпечатку датасета.
3. **RRF** (`k = 60`) объединяет два ранжирования:
   `score = Σ 1 / (k + rank_i)`.
4. Берутся top-k = 5 кейсов; они попадают в `state.rag_context` и в промпт
   ModelSelector.

База знаний — 1200 синтетических кейсов (`backend/data/knowledge_base.py`):
8+ доменов, разные типы задач, модели, гиперпараметры, метрики и текстовые
описания. Глоссарий — 500+ терминов по ML, бизнесу, статистике, retention и
качеству данных.

Индекс строится лениво под `asyncio.Lock` и переиспользуется процессом. Если
`faiss` недоступен — используется NumPy; если недоступен Qdrant — FAISS/NumPy;
если нет `sentence-transformers` — hashing-эмбеддинги. Система остаётся
работоспособной при отсутствии любого из этих компонентов.

### 2.8. LLM-провайдеры и fallback

Провайдеры: `backend/core/llm/providers/`

| Провайдер | Когда используется | Особенности |
|---|---|---|
| `mock` | по умолчанию, тесты, offline | детерминированный выбор модели и оценок; не требует сети |
| `ollama` | локальная LLM | `/api/chat`, `tools`, `format=json`, seed; health через `/api/tags` |
| `hf` | локальная HuggingFace-модель | загрузка модели в процесс |
| `api` | OpenAI-совместимый API | ключ, base URL, модель |

`LLMManager` (`backend/core/llm/manager.py`):

- выбирает primary и fallback;
- делает до `LLM_MAX_RETRIES` попыток с нарастающей паузой;
- проверяет, что имя инструмента входит в разрешённый набор;
- при исчерпании попыток переключается на fallback;
- логирует каждый вызов в `llm_calls` с хешами промпта и ответа;
- считает токены через tiktoken;
- хранит `last_usage` и суммарные токены.

Mock-провайдер — не «заглушка-константа»: он выбирает модель по профилю таблицы
(число строк, признаков, пропусков, сезонность, номер итерации), а оценку Critic
считает формулой от F1, ROC-AUC, переобучения, валидности и числа замечаний.
Благодаря этому offline-прогон воспроизводим и осмыслен.

### 2.9. Журналы: `reasoning_logs` и `llm_calls`

Две независимые таблицы аудита.

**`reasoning_logs`** — шаги агентов:

| Поле | Смысл |
|---|---|
| `span_id`, `parent_id` | иерархия шагов (дерево) |
| `agent_name` | supervisor / data_analyst / model_selector / validator / critic / editor |
| `step` | `rag.retrieval`, `llm.tool_call`, `tool.execution`, `pipeline.waiting_for_human` и т.д. |
| `input_summary`, `output_summary` | краткие срезы входа и выхода |
| `parameters_json` | параметры шага |
| `status` | ok / fallback / error / hitl |
| `tokens`, `latency_ms` | стоимость и длительность |
| `started_at`, `finished_at` | тайминги |

API `GET /tasks/{id}/reasoning` возвращает и плоский список, и дерево.

**`llm_calls`** — журнал обращений к модели:

| Поле | Смысл |
|---|---|
| `request_id`, `agent_name`, `provider`, `model` | кто и куда обращался |
| `prompt_hash`, `response_hash` | SHA-256, чтобы не хранить сырые промпты |
| `prompt_tokens`, `completion_tokens` | расход токенов |
| `latency_ms`, `status`, `error` | результат |
| `fallback_used` | сработал ли fallback |

Просмотр — `GET /admin/llm/...` и страница «Админ-панель».

### 2.10. HITL и активное обучение

**HITL** включается, когда после всех итераций качество не достигло порога:
`_finish_or_hitl` видит `compute_final() == false`, `critic_failed == false`,
`allow_hitl == true` и создаёт `HITLRequest`.

Что происходит:

1. задача получает статус `waiting_for_human`;
2. в `HITLRequest.options` сохраняются текущая модель, порог, метрики, замечания,
   доступные действия;
3. человек (роль `editor` или `admin`) вызывает `POST /hitl/{task_id}/resolve`;
4. `PipelineService.resume` загружает состояние, снимает `allow_hitl` и вызывает
   `Supervisor.resume`.

Действия:

| Действие | Поведение |
|---|---|
| `accept` | восстановить лучший результат и финализировать |
| `change_model` | Editor применяет новую модель, затем повторный цикл |
| `change_threshold` | Editor меняет порог, затем повторный цикл |
| `retry` | повторный подбор с замечаниями Critic |

**Активное обучение** (`backend/hitl/active_learning.py`):

- после успешной задачи читает `predictions.csv`;
- считает неопределённость `1 − |p − 0.5| × 2`;
- берёт 20 самых неопределённых примеров;
- достаёт исходные признаки по `test_index` из `PreparedDataset`;
- сохраняет `ActiveLearningItem` для разметки человеком.

**Обратная связь** (`backend/hitl/feedback.py`):

- человек подтверждает или исправляет метку;
- если метка исправлена и `add_to_kb=true`, создаётся кейс `fb-<id>` в базе знаний;
- кейс получает PCA-эмбеддинг отпечатка датасета;
- retrieval-индекс инвалидируется, чтобы новый кейс стал доступен.

Так замыкается цикл «прогноз → неопределённость → человек → база знаний → RAG».

### 2.11. Ablation-оценка

Runner: `backend/evaluation/runner.py`.

Сетка по умолчанию:

- 8 режимов (`DEFAULT_MODES`);
- доли данных `[0.1, 0.2, 0.5, 1.0]`;
- `repeats = 1` в `EvalConfig` и CLI; константа `EVAL_REPEATS = 3` объявлена в
  `core/constants.py`, но runner'ом не используется — число повторов задаётся
  конфигом/флагом `--repeats`;
- seed 42.

Для каждой доли строится **стратифицированная** подвыборка: из каждого класса
берётся пропорциональная часть, затем строки перемешиваются. Это сохраняет долю
оттока и не даёт «схлопнуть» редкий класс.

Каждый запуск идёт через `pipeline_service.run(..., force=True)`, чтобы обойти
кэш и получить честное время выполнения. Результаты:

- `data/artifacts/eval/eval_<run_id>.json` — полные записи;
- `data/artifacts/eval/eval_<run_id>.csv` — таблица для анализа;
- `data/artifacts/report/eval_<run_id>_summary.md` — сводка;
- записи `EvaluationResult` и `ModelComparison` в БД.

Статистика (`backend/core/metrics.py`):

- парный t-тест Стьюдента (`ttest_rel`);
- тест Вилкоксона;
- размер эффекта Cohen's d для парных разностей;
- Holm-Bonferroni для множественных сравнений;
- bootstrap-интервалы;
- Diebold-Mariano для временных рядов.

Сравнение идёт по одинаковым долям данных: для каждого режима берётся вектор F1
по долям, затем он сравнивается с вектором `full`.

### 2.12. Кэш, фоновые задания и Celery

**Кэш результатов** (`backend/db/models.py`, `CacheEntry`):

- ключ — `predict:<sha256>` от содержимого датасета, target, типа задачи, режима,
  порога, горизонта и частоты;
- при попадании создаётся новая задача со статусом `completed` и `cached=true`,
  но артефакты и отчёт берутся из кэша;
- `force=true` обходит кэш;
- `CACHE_BACKEND=memory` отключает дисковый кэш.

**Фоновые задания в процессе** (`backend/services/jobs.py`):

- `JobRegistry` хранит до 100 заданий;
- статусы `queued/running/completed/failed`;
- прогресс-записи и результат;
- используется для async-запусков ablation из Streamlit.

**Celery** (`backend/worker/`):

| Задача | Очередь | Назначение |
|---|---|---|
| `run_forecast` | `forecast` | фоновый агентный прогноз |
| `batch_predict` | `forecast` | пакетный инференс |
| `run_eval` | `eval` | ablation-сетка |
| `index_knowledge_base` | `maintenance` | переиндексация RAG |
| `clear_cache` | `maintenance` | очистка кэша |
| `import_glossary` | `maintenance` | импорт глоссария |
| `cleanup_old_predictions` | `maintenance` | удаление старых предсказаний |
| `dispose_engine` | `maintenance` | освобождение соединений |

Расписание beat:

- переиндексация KB — каждые 6 часов (минута 7);
- очистка кэша — ежедневно в 3:23;
- очистка старых предсказаний — воскресенье в 4:41.

На Windows Celery требует особого event loop; `backend/worker/async_runner.py`
держит постоянный loop, чтобы async-сессии не создавались заново на каждую задачу.

### 2.13. Ошибки, статусы, таймауты

**Статусы задачи:**

| Статус | Кто ставит |
|---|---|
| `pending` | `repo.create_forecast_task` при создании записи |
| `queued` | `POST /predict` при `async_mode=true` |
| `running` | `Supervisor.run`, `Supervisor.resume` |
| `waiting_for_human` | `Supervisor._request_hitl` |
| `completed` | `Supervisor._finalize`, `_restore_cached` |
| `failed` | `Supervisor.run/resume` при исключении, `_execute_in_background` |

Важно: при `async_mode=true` запись сначала создаётся со статусом `pending`,
затем route возвращает ответ с `queued=true`, а фактический статус в БД меняется
на `running`, когда задача начнёт выполняться.

**Обработка ошибок:**

- `PipelineError` → HTTP 422 (неверный режим, порог, путь, формат);
- `InferenceError`, `EnsembleError` → HTTP 422;
- `MFLException` → единый JSON-ответ с заданным `status_code`;
- неожиданные исключения → стандартный 500 FastAPI;
- middleware добавляет `X-Request-ID` и `X-Process-Time-Ms` в каждый ответ;
- RAG-ошибки логируются и не ломают пайплайн;
- ошибка Critic не подменяется оценкой — ставится `critic_failed`;
- ошибка LLM → retry, затем fallback, затем детерминированное правило выбора.

**Таймауты:**

- `LLM_TIMEOUT=120` для LLM;
- nginx: `proxy_read_timeout 1800s` для API и 24 часа для WebSocket Streamlit;
- Celery: 30 минут на индексацию, 60 минут на ablation;
- healthcheck контейнеров: 30–60 секунд.

**Отмена:** отдельного endpoint отмены нет; фоновые задания живут в процессе и
завершаются по таймауту/исключению. Это осознанное ограничение учебного проекта.

---

## 3. Технологии

| Технология | Где используется | Зачем |
|---|---|---|
| Python 3.10+ | весь проект | язык |
| FastAPI | `backend/api/` | HTTP API, OpenAPI, DI |
| Uvicorn | `Dockerfile`, запуск | ASGI-сервер |
| Pydantic v2 | `core/models.py`, `api/schemas.py`, `llm/tools.py` | валидация данных и tool-схем |
| pydantic-settings | `core/config.py` | конфигурация из `.env` |
| SQLAlchemy 2 async | `db/` | ORM и async-сессии |
| aiosqlite / asyncpg | локально / Docker | драйверы SQLite и PostgreSQL |
| pandas, numpy | `tabular/`, `evaluation/`, `retrieval/` | таблицы, матрицы, статистика |
| scikit-learn | `tabular/`, `services/` | препроцессинг, модели, метрики |
| XGBoost | `tabular/training.py`, `timeseries/` | градиентный бустинг |
| statsmodels | `timeseries/`, `core/metrics.py` | SARIMA, ETS, ADF, STL, Ljung-Box |
| scipy | `core/metrics.py`, `evaluation/` | t-тест, Вилкоксон |
| rank-bm25 | `retrieval/bm25_index.py` | лексический поиск |
| FAISS | `retrieval/vector_index.py` | локальный векторный индекс |
| qdrant-client | `retrieval/vector_index.py` | внешний векторный индекс |
| sentence-transformers (опц.) | `data/embeddings.py` | семантические эмбеддинги |
| joblib | `tabular/`, `data/` | сохранение моделей и эмбеддеров |
| httpx | `llm/providers/`, `utils/llm_client.py` | HTTP к Ollama/API |
| tiktoken | `utils/llm_logger.py` | подсчёт токенов |
| bcrypt | `utils/security.py` | хеши паролей |
| PyJWT | `utils/security.py` | JWT HS256 |
| Celery + Redis | `worker/` | фоновые задачи и расписание |
| Streamlit | `frontend/streamlit_app/` | UI из 8 страниц |
| requests | `frontend/common.py` | HTTP-клиент из UI |
| Docker Compose | `docker-compose.yml` | единый стек |
| nginx | `infrastructure/nginx.conf` | прокси и WebSocket |
| pytest + pytest-asyncio | `tests/` | 92 теста, покрытие backend 71 % |
| ruff | `pyproject.toml` | линтер, длина строки 110 |

Отдельно стоит отметить: **никаких фреймворков агентов**. Промпты, схемы
инструментов, парсинг JSON, RRF, retry/fallback и HITL написаны вручную — это
требование методички и одновременно главный источник сложности кода.

---

## 4. Структура репозитория

```
mfl-project/
├── backend/
│   ├── agents/          Supervisor + 5 агентов + базовый класс и tracer
│   ├── api/
│   │   ├── main.py      create_app, lifespan, middleware, handlers
│   │   ├── deps.py      JWT, роли, optional user
│   │   ├── schemas.py   Pydantic-схемы API
│   │   └── routes/      health, auth, datasets, predict, tasks, hitl, admin, eval
│   ├── core/
│   │   ├── config.py    Settings, пути, валидация
│   │   ├── constants.py режимы, пороги, роли, инструменты
│   │   ├── models.py    ForecastState, ToolCall, EvalRequest, ...
│   │   ├── metrics.py   метрики и статистические тесты
│   │   └── llm/         manager, tools, providers/{mock,ollama,hf_local,api}
│   ├── data/            synthetic, datasets, knowledge_base, glossary, embeddings
│   ├── db/              models.py, repositories.py, session.py
│   ├── evaluation/      runner.py (ablation)
│   ├── hitl/            active_learning.py, feedback.py
│   ├── retrieval/       service, hybrid_retriever, bm25_index, vector_index
│   ├── services/        pipeline, inference, ensemble, jobs, seed
│   ├── tabular/         preprocessing, features, training
│   ├── timeseries/      preprocessing, classical
│   ├── utils/           logging, ids, security, llm_logger, llm_client, json
│   └── worker/          celery_app, tasks, async_runner
├── frontend/streamlit_app/
│   ├── app.py           навигация st.navigation
│   ├── common.py        HTTP-клиент, авторизация, poll_job
│   └── views/           8 страниц
├── scripts/
│   ├── bootstrap.py
│   ├── generate_data.py
│   ├── generate_knowledge_base.py
│   ├── import/          add_glossary.py, add_kb.py, create_admin.py
│   └── eval/            run_eval.py, plot_results.py
├── tests/               13 файлов, 92 теста
├── infrastructure/      nginx.conf
├── data/                samples, import, artifacts, uploads
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── README.md
├── REPORT.md            результаты ablation
└── REPORT_ARCHITECTURE.md  этот отчёт
```

### Слои и зависимости

```
┌────────────────────────────────────────────┐
│ UI (Streamlit, 8 страниц)                  │
└───────────────┬────────────────────────────┘
                │ HTTP + JWT
┌───────────────▼────────────────────────────┐
│ API (FastAPI): routes → schemas → deps     │
└───────────────┬────────────────────────────┘
                │
┌───────────────▼────────────────────────────┐
│ Services: PipelineService, inference,      │
│ ensemble, jobs, seed                       │
└───────┬───────────────┬────────────────────┘
        │               │
┌───────▼───────┐ ┌─────▼──────────┐
│ Supervisor    │ │ Evaluation     │
│ + 5 агентов   │ │ runner         │
└───┬───────┬───┘ └─────┬──────────┘
    │       │           │
┌───▼───┐ ┌─▼─────────┐ │
│ LLM   │ │ Retrieval │ │
│ tools │ │ BM25+vec  │ │
└───┬───┘ └─────┬─────┘ │
    │           │       │
┌───▼───────────▼───────▼────────────────────┐
│ Tabular / Timeseries (sklearn, xgboost,    │
│ statsmodels) + DB (SQLAlchemy) + Cache     │
└────────────────────────────────────────────┘
```

Зависимости направлены вниз: агенты не знают про FastAPI, retrieval не знает про
Streamlit, а `core` не импортирует `services`. Единственное исключение —
`backend/services/pipeline.py`, который связывает Supervisor, БД, кэш и HITL.

---

## 5. Связи «логика → файл → технология → результат»

### 5.1. Основные сценарии

| Логика | Файлы | Технологии | Результат |
|---|---|---|---|
| приём запроса | `api/routes/predict.py`, `api/schemas.py` | FastAPI, Pydantic | `ForecastRequest` |
| проверка пути | `services/pipeline.py` (`resolve_dataset_path`) | pathlib | разрешённый путь в `data/` |
| кэш | `services/pipeline.py`, `db/repositories.py` | SHA-256, SQLAlchemy | `cached=true` или новая задача |
| профилирование | `agents/data_analyst.py`, `tabular/preprocessing.py`, `tabular/features.py` | pandas, sklearn | `PreparedDataset`, fingerprint |
| выбор модели | `agents/model_selector.py`, `core/llm/tools.py` | LLM, Pydantic | tool call |
| обучение | `tabular/training.py`, `services/inference.py` | sklearn, XGBoost, joblib | модель, `predictions.csv`, метрики |
| RAG | `retrieval/*`, `data/embeddings.py` | BM25, FAISS/Qdrant, NumPy | top-5 кейсов |
| валидация | `agents/validator.py` | чистый Python | `validation_passed`, issues |
| критика | `agents/critic.py` | LLM + JSON parser | оценка 0–10 |
| коррекция | `agents/editor.py` | LLM + правила | новые параметры/порог |
| оркестрация | `agents/supervisor.py` | asyncio, snapshot | бюджет, rollback, отчёт |
| HITL | `agents/supervisor.py`, `hitl/*`, `db/repositories.py` | SQLAlchemy | `HITLRequest`, `waiting_for_human` |
| активное обучение | `hitl/active_learning.py` | pandas, numpy | 20 неопределённых примеров |
| ablation | `evaluation/runner.py`, `core/metrics.py` | pandas, scipy | JSON/CSV/MD + статистика |
| фоновые задачи | `worker/tasks.py`, `worker/celery_app.py` | Celery, Redis | очереди и расписание |
| UI | `frontend/streamlit_app/*` | Streamlit, requests | 8 страниц |
| аудит | `agents/base.py`, `utils/llm_logger.py` | SQLAlchemy, hashlib | `reasoning_logs`, `llm_calls` |

### 5.2. Режим → что реально выполняется

| Режим | Ветка в коде | Что происходит |
|---|---|---|
| `baseline` | `_run_pipeline`: `use_critic=false`, `use_editor=false` | выбор модели → Validator → `agents_disabled` |
| `kb_glossary` | то же + `use_glossary=true` | то же, глоссарий в промпте |
| `rag_bm25` | `_retrieve` с `mode="bm25"` | BM25-кейсы → выбор модели → Validator |
| `rag_hybrid` | `_retrieve` с `mode="hybrid"` | BM25+vector+RRF → выбор модели → Validator |
| `agents_only` | `use_critic=true`, `use_editor=true` | полный цикл Critic/Editor без KB |
| `rag_hybrid_critic` | `use_critic=true`, `use_editor=false` | RAG + Critic, финализация после первой оценки |
| `rag_hybrid_editor` | `use_critic=false`, `use_editor=true` | из-за `_compute_final` цикл Editor не запускается |
| `full` | всё включено | полный цикл |

### 5.3. Статус → кто выставляет

| Статус | Файл / функция |
|---|---|
| `queued` | `api/routes/predict.py` (`predict`, ветка async) |
| `running` | `agents/supervisor.py` (`run`, `resume`) |
| `waiting_for_human` | `agents/supervisor.py` (`_request_hitl`) |
| `completed` | `agents/supervisor.py` (`_finalize`), `services/pipeline.py` (`_restore_cached`) |
| `failed` | `agents/supervisor.py` (`run`, `resume`), `api/routes/predict.py` (`_execute_in_background`) |

### 5.4. Симптом → где искать

| Симптом | Где смотреть |
|---|---|
| «Неизвестный режим» | `EVAL_MODES` в `core/constants.py`, `apply_eval_mode` |
| «Датасет должен находиться в data/» | `resolve_dataset_path` в `services/pipeline.py` |
| Модель всегда одна и та же | `MockProvider` или `_default_tool` в `model_selector.py` |
| LLM отвечает, но вызов не принимается | `_validate_call`, `ToolRegistry.execute`, `core/llm/tools.py` |
| Critic всегда `critic_failed` | `_extract_json_spans` в `agents/critic.py`, формат ответа провайдера |
| HITL не создаётся | `allow_hitl`, `_finish_or_hitl`, `compute_final` |
| Задача зависла в `waiting_for_human` | `POST /hitl/{task_id}/resolve`, `PipelineService.resume` |
| RAG ничего не находит | `retrieval/service.py`, индекс KB, `EMBEDDING_BACKEND`, `VECTOR_BACKEND` |
| Медленный первый прогноз | ленивая сборка BM25/FAISS-индекса в `retrieval/service.py` |
| Кэш не срабатывает | `cache_key` (входит ли `force`, менялся ли файл), `CACHE_BACKEND` |
| Ablation даёт одинаковые метрики | mock-провайдер, отключённый Critic, `_compute_final` |
| Ошибка 422 на `/predict` | `PipelineError`, `ForecastRequest.eval_mode` validator |
| Ошибка 500 | `X-Request-ID` → логи `logs/app.log` → `reasoning_logs` |
| Celery не берёт задачу | `WORKER_MODE`, `CELERY_BROKER_URL`, очереди в `celery_app.py` |
| Streamlit не видит API | `MFL_API_URL`, `frontend/common.py` |

---

## 6. Полный путь запроса `POST /predict`

Ниже — что происходит с момента нажатия кнопки в Streamlit до готового отчёта.

1. **UI.** Страница «Прогноз оттока» (`views/forecast.py`) собирает датасет, режим,
   порог, `async_mode` и отправляет JSON через `common.api_post`.
2. **FastAPI.** `api/routes/predict.py::predict` принимает `ForecastRequest`.
   Pydantic проверяет поля; отдельный validator проверяет `eval_mode`.
3. **Параметры.** `_params` превращает запрос в `PipelineParams`.
4. **Путь.** `PipelineService.create_task` вызывает `resolve_dataset_path`:
   относительный путь ищется в `data/`, затем в корне; проверяется, что файл
   лежит в разрешённом корне и имеет поддерживаемое расширение.
5. **Кэш.** Считается SHA-256 содержимого файла + параметры → `cache_key`.
   Если `CACHE_BACKEND=db` и `force=false`, выполняется `cache_get`.
6. **Кэш-попадание.** `_restore_cached` создаёт новую задачу с новым `task_id`,
   подставляет отчёт, ставит `completed`, возвращает `cached=true`.
7. **Новая задача.** `_build_state` создаёт `ForecastState` (task_id, series_id,
   тип задачи, target, путь, порог, флаги режима) и запись `ForecastTask` в БД
   со статусом `pending`.
8. **Async-ветка.** Если `async_mode=true`:
   - при `WORKER_MODE=celery` — `run_forecast.delay(task_id)`;
   - иначе — `asyncio.create_task(_execute_in_background(...))`;
   - ответ сразу `queued=true`.
9. **Sync-ветка.** Иначе сразу `pipeline_service.execute`.
10. **Supervisor.** Создаёт `ReasoningTracer`, агентов, ставит `running`,
    сбрасывает поля прошлого запуска и пишет состояние в БД.
11. **DataAnalyst.** Читает таблицу, определяет target и тип задачи, чистит
    ID-колонки, строит препроцессор, делит train/test, сохраняет
    `PreparedDataset`, считает fingerprint и сводку.
12. **ModelSelector: RAG.** Если `use_kb`, формирует текстовый запрос, ищет кейсы
    (BM25 + вектор + RRF), складывает их в `state.rag_context`. Ошибки RAG
    игнорируются.
13. **ModelSelector: глоссарий.** Если `use_glossary`, добавляет до 8 терминов.
14. **ModelSelector: LLM.** Отправляет промпт с каталогом инструментов. Провайдер
    возвращает `ToolCall`. Manager проверяет имя, Pydantic — аргументы. До 3
    попыток, затем fallback-провайдер, затем правило по умолчанию.
15. **ToolRegistry.** `execute` запускает обучение в `asyncio.to_thread`:
    препроцессинг, fit, подбор порога, метрики, `overfit_gap`, joblib-артефакт,
    `predictions.csv`.
16. **Validator.** Проверяет длины, NaN, диапазон вероятностей, F1, ROC-AUC,
    выигрыш порога, дисбаланс, переобучение. Пишет `validation_passed` и issues.
17. **Critic.** LLM-судья получает метрики и замечания, возвращает JSON с оценкой
    0–10. При невалидном JSON — `critic_failed=true`, без подстановки оценки.
18. **Решение Supervisor.** Если оценка ≥ 7 и Validator пройден — финализация.
    Иначе считается адаптивный бюджет и запускается цикл Editor.
19. **Цикл Editor.** Снимок состояния → Editor предлагает правку → ModelSelector
    переобучает → Validator/Critic проверяют → если качество не выросло,
    состояние откатывается. Не более 3 итераций.
20. **HITL.** Если качество так и не достигнуто и `allow_hitl=true`, создаётся
    `HITLRequest`, статус `waiting_for_human`, ответ содержит причину и варианты.
21. **Финализация.** `_restore_best` восстанавливает лучший результат, собирается
    `final_report`: выбранная модель, параметры, метрики, валидация, оценка Critic,
    бюджет, причина остановки, RAG-кейсы, важности признаков, пути к артефактам,
    сводка датасета, LLM-провайдер, HITL, заметки Editor, диагностика, reasoning_log.
22. **Сохранение.** `update_task` пишет статус `completed`, состояние и отчёт.
    При успехе результат кладётся в кэш.
23. **Активное обучение.** Если включено, из `predictions.csv` выбираются 20
    самых неопределённых примеров и сохраняются в `active_learning_items`.
24. **Ответ.** `ForecastResponse` содержит `task_id`, `status`, `cached`, `queued`,
    краткое состояние, полный отчёт, reasoning_log и RAG-контекст.
25. **UI.** Страница рисует метрики, таблицу моделей, важности признаков,
    рассуждения и ссылки на артефакты.

---

## 7. Что менять, чтобы изменить поведение

| Хочу | Где менять |
|---|---|
| Добавить новый алгоритм | `core/constants.py` (имя), `core/llm/tools.py` (Pydantic-схема и ToolSpec), `tabular/training.py` (fit), при необходимости `timeseries/classical.py` |
| Изменить набор признаков / препроцессинг | `tabular/preprocessing.py`, `tabular/features.py` |
| Изменить правило выбора модели в mock | `core/llm/providers/mock.py` |
| Подключить реальную LLM | `.env`: `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`; логика — `core/llm/manager.py`, `providers/ollama.py` |
| Добавить нового провайдера | новый класс в `core/llm/providers/`, ветка в `build_provider` |
| Изменить промпт ModelSelector | `agents/model_selector.py::SYSTEM_PROMPT` |
| Изменить критерии Validator | `agents/validator.py` |
| Изменить порог прохождения Critic | `CRITIC_PASS_THRESHOLD` в `core/constants.py` |
| Изменить формулу качества / rollback | `Supervisor._quality`, `_is_improvement`, `_snapshot` |
| Изменить бюджет итераций | `_adaptive_budget`, `MAX_PIPELINE_ITERATIONS`, `ADAPTIVE_BUDGET_*` |
| Добавить HITL-действие | `HITL_ACTIONS` в `core/constants.py`, `Editor`, `Supervisor.resume` |
| Изменить RAG (top-k, RRF) | `.env`: `RAG_TOP_K`, `RAG_RRF_K`; `retrieval/service.py`, `hybrid_retriever.py` |
| Сменить векторный бэкенд | `.env`: `VECTOR_BACKEND=faiss|qdrant|numpy` |
| Сменить эмбеддинги | `.env`: `EMBEDDING_BACKEND`; `data/embeddings.py` |
| Пополнить базу знаний | `data/knowledge_base.py`, `scripts/import/add_kb.py`, `POST /admin/kb` |
| Пополнить глоссарий | `data/glossary_data.py`, `scripts/import/add_glossary.py` |
| Изменить режимы ablation | `EVAL_MODES` в `core/constants.py`, `evaluation/runner.py` |
| Изменить сетку оценки | `EvalConfig` / CLI `--fractions`, `--repeats`, `--seed` |
| Изменить статистические тесты | `evaluation/runner.py::_paired_comparisons`, `core/metrics.py` |
| Изменить кэш | `cache_key`, `CACHE_BACKEND`, `services/pipeline.py` |
| Изменить фоновые задачи | `worker/tasks.py`, `worker/celery_app.py` (очереди и beat) |
| Добавить endpoint | новый роутер в `api/routes/`, подключить в `api/main.py` |
| Изменить авторизацию/роли | `utils/security.py`, `api/deps.py`, `api/routes/auth.py` |
| Изменить UI | `frontend/streamlit_app/views/*.py`, `app.py`, `common.py` |
| Изменить ответ API | `api/schemas.py`, `_response` в `api/routes/predict.py` |
| Добавить поле в состояние | `core/models.py::ForecastState` (+ snapshot-поля в Supervisor, если нужно откатывать) |

---

## 8. Запуск и проверка

### Локально

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python -m scripts.bootstrap
uvicorn backend.api.main:app --reload --port 8000
streamlit run frontend/streamlit_app/app.py
```

Проверки:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"dataset_path":"samples/churn.csv","eval_mode":"full","force":true}'
```

Swagger: <http://localhost:8000/docs>. UI: <http://localhost:8501>.
Демо-админ: `admin@example.com` / `Admin12345`.

### Docker

```bash
cp .env.example .env
docker compose up --build
```

UI за nginx: <http://localhost:8080>. Для реальной LLM:

```bash
docker compose --profile llm up -d ollama
docker exec -it mfl-churn-ollama-1 ollama pull qwen2.5:7b-instruct
LLM_PROVIDER=ollama docker compose up -d app worker
```

### Тесты

```bash
python -m pytest --cov=backend --cov-report=term-missing
```

92 теста, покрытие backend 71 %. Тесты изолированы: временная БД, временные
каталоги, mock-LLM, NumPy-векторы, 60 кейсов KB и 40 терминов глоссария.

### Ablation

```bash
python -m scripts.eval.run_eval --fractions 0.1 0.2 0.5 1.0 --repeats 1 --seed 42
```

Артефакты: `data/artifacts/eval/*.json|csv`,
`data/artifacts/report/*_summary.md`. Результаты и интерпретация — в `REPORT.md`.

---

## 9. Резюме одной фразой

**MLF Churn Agents — это вручную собранный мультиагентный конвейер, который
профилирует таблицу, ищет похожие кейсы в RAG, выбирает и обучает модель через
tool calling, проверяет её Validator'ом и Critic'ом, правит или откатывает
изменения под управлением Supervisor'а, объясняет каждый шаг в журналах, умеет
останавливаться на человека и измеряет вклад своих частей ablation-экспериментом.**
