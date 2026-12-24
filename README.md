# Churn MLOps

![CI](https://github.com/m5tshift/mlops-course/actions/workflows/ci.yml/badge.svg)

Сквозной проект курса по [MLOps](https://github.com/alsu124/mlops-deploy-course):
предсказание оттока клиентов телеком-оператора по табличным данным.
Задача бинарной классификации — определить, уйдёт ли клиент.
Для обучения используется синтетический датасет с фиксированным seed.

## Как запустить

Нужны Python 3.11 и Make. Команды ниже предназначены для macOS/Linux.

```bash
git clone https://github.com/m5tshift/mlops-course.git
cd mlops-course
python3.11 -m venv .venv
source .venv/bin/activate
make install
make check                         # проверка окружения
make data                          # генерация data/raw/churn.csv
make prepare                       # подготовка train/val/test
make train                         # обучение и расчёт метрик
```

Для Windows см. [настройку окружения по ОС](https://github.com/alsu124/mlops-deploy-course/blob/main/SETUP_BY_OS.md).

Модель сохраняется в `models/model.joblib`, метрики — в
`reports/train_metrics.json`. Алгоритм выбирается через `train.model` в
[params.yaml](params.yaml): `logreg`, `random_forest` или `gradient_boosting`.
После изменения параметров повторите `make train`.

## Данные

Сырые данные и модель версионируются в [DVC](https://dvc.org). В Git лежат только указатели
`data/raw/churn.csv.dvc` и `models/model.joblib.dvc` с хешами, сами файлы — в remote.
Описание полей и известных дефектов — в [паспорте датасета](data/README.md).

Remote по умолчанию — `minio`: бакет `s3://mlops/churn` в MinIO на `http://localhost:9000`.
Ключи доступа в Git не хранятся, они задаются в `.dvc/config.local`.

Как получить данные:

```bash
docker run -d --name minio -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin -e MINIO_ROOT_PASSWORD=minioadmin \
  cgr.dev/chainguard/minio server /data --console-address ":9001"   # после перезагрузки: docker start minio
# в консоли http://localhost:9001 (minioadmin / minioadmin) создать бакет mlops
dvc remote modify --local minio url s3://mlops/churn
dvc remote modify --local minio endpointurl http://localhost:9000
dvc remote modify --local minio access_key_id minioadmin
dvc remote modify --local minio secret_access_key minioadmin
dvc pull
```

MinIO запускается локально, поэтому на новой машине бакет пуст и `dvc pull` ничего не скачает.
В этом случае данные можно сгенерировать заново: `make data` с тем же seed даёт побайтово тот же
`churn.csv`, его хеш совпадает с `.dvc`-файлом. Дальше `make prepare && make train`.

После изменения данных или модели: `dvc add <файл>`, коммит `.dvc`-файла, `dvc push`.

### Почему `.dvc`-файл коммитится, а датасет — нет

`.dvc`-файл — маленький текстовый указатель: хеш и размер данных. В Git он связывает коммит кода
с конкретной версией данных: `git checkout` + `dvc checkout` возвращают их вместе. Сам датасет
большой и бинарный, Git хранит каждую его версию целиком и навсегда раздувает историю,
а сравнивать такие файлы построчно бессмысленно.

Если сделать наоборот, сломается всё: без `.dvc`-файла в Git DVC не знает, какую версию данных
скачать для коммита, и откат кода больше не возвращает данные. Датасет в Git раздувает
репозиторий, упирается в лимиты GitHub на размер файлов и дублирует хранилище DVC.

## Пайплайн

Весь цикл (`generate` → `prepare` → `validate` → `train` → `evaluate`) описан в `dvc.yaml` и запускается одной командой:

```bash
make pipeline
```

### Что произойдёт, если убрать `src/features.py` из `deps` стадии `train`

При изменении препроцессора (`src/features.py`) DVC не увидит изменений во входах `train`, пропустит стадию и оставит старую модель и старые метрики в `dvc.lock`. Это опаснее ошибки, роняющей скрипт: падение сразу видно в логах и CI, а здесь пайплайн завершается без ошибок, но модель перестаёт соответствовать текущему коду, и тихая рассинхронизация может долго оставаться незамеченной.

## Выбор модели

- **Выбранная модель:** `logreg` (`C=0.05`, `max_iter=1000`).
- **Критерий выбора:** максимальный `ROC-AUC` и `PR-AUC` среди 10 прогонов по трём алгоритмам в MLflow (`reports/LEADERBOARD.md`): на валидации `ROC-AUC = 0.8088`, `PR-AUC = 0.5194`, на отложенном тесте `ROC-AUC = 0.8075`, `PR-AUC = 0.5279`.
- **Порог классификации:** `evaluate.threshold = 0.241` (подобран по максимуму F1 на валидации). При доле оттока ~20.6 % стандартный порог `0.5` даёт низкую полноту (`F1 = 0.3808`), тогда как `0.241` поднимает `F1` до `0.5404` на валидации (`0.5356` на тесте). Потерять уходящего клиента дороже, чем направить удержание лояльному.

### Зачем логировать `data_md5` в MLflow, если `git_sha` уже логируется

`git_sha` фиксирует коммит кода и `dvc.lock`, но не гарантирует совпадение фактических данных на диске при прямом запуске `python -m src.train`: данные могли быть перегенерированы локально без коммита `dvc.lock` или подтянуты из другой ветки. Кроме того, тег `data_md5` в MLflow позволяет мгновенно фильтровать и группировать прогоны по версии датасета прямо в UI и через API, не вытаскивая `dvc.lock` из каждого коммита.

## Тестирование

Запуск тестов и замера покрытия:

```bash
make test
pytest --cov=src --cov-report=term-missing
```

Набор включает 23 теста (`tests/test_data.py`, `tests/test_features.py`, `tests/test_model.py`, `tests/test_smoke.py`), проходящих менее чем за 1 секунду без предварительного запуска пайплайна:
- **Данные:** схема, невырожденность таргета, диапазоны, `clean()`, детерминированность и непересекаемость сплитов, отсутствие дубликатов `customer_id` и утечки `churn`/`customer_id` в признаки.
- **Препроцессинг:** неизвестная категория, независимость от порядка колонок, датафрейм из одной строки.
- **Модель:** направленные поведенческие тесты (звонки в поддержку, длительность контракта, наличие техподдержки), валидность вероятностей, независимость от батча, порог качества `ROC-AUC > 0.70`, детерминированность переобучения, 2 метаморфных теста (дублирование строки, лишняя неиспользуемая колонка) и тест производительности (`@pytest.mark.slow`, 1000 строк < 1 с).

### Покрытие кода

Суммарное покрытие по `src/` — **25 %** (`src/features.py` — 100 %, `src/logging_setup.py` — 100 %, `src/config.py` — 88 %, `src/data/generate.py` — 68 %, `src/data/prepare.py` — 51 %).

Гнаться за 100 % в ML-проекте бессмысленно:
- **CLI-обвязка `main()` и файловый I/O** (`generate.py`, `prepare.py`, `train.py`, `evaluate.py`, `validate.py`, `smoke_check.py`) проверяются сквозным запуском `dvc repro`, а юнит-тесты с моками чтения/записи CSV тестируют сами моки, а не логику.
- **Визуализация и логирование в MLflow** (`log_to_mlflow`, сохранение графиков `matplotlib`) — интеграционный код; поломка в нём не влияет на математику модели и ловится при запуске трекинга.
- **Загрузка из внешнего реестра** (`src/service/model_loader.py`) проверяется интеграционно с MLflow и сервисом FastAPI (занятие 10).

## CI (09-ci-github-actions)

[.github/workflows/ci.yml](.github/workflows/ci.yml) запускается на PR и push в `main`:
- `quality` — `ruff check`, `ruff format --check`, `pytest --cov=src`.
- `pipeline` — `generate --n 4000`, `prepare`, `train --no-mlflow`, `evaluate`, артефакт `reports/` и комментарий с метриками в PR.
- Кэширование `pip`: первый прогон (CI #1) — 1m 32s, повторный с кэшем (CI #2) — 1m 23s.
- Блокировка мержа при красном CI — [ci_blocked.png](reports/ci_blocked.png).

**Почему `pytest` в CI полезнее, чем в `pre-commit`:** CI нельзя обойти (`--no-verify`), он всегда запускается на чистой машине без локального мусора и не тормозит локальные коммиты.

## Инференс-сервис (10-fastapi-service)

Запуск: `make serve` (Swagger UI — `http://localhost:8000/docs`). Каждый ответ содержит заголовок `X-Request-ID`.

| Метод и путь | Назначение | Коды ответа |
|---|---|---|
| `GET /health` | Статус сервиса (`ok` / `degraded`), `model_loaded`, `model_version` | `200` |
| `GET /version` | Версия сервиса (`service_version`), `model_version` и детали (`git_sha`, источник) | `200` |
| `GET /metrics` | Метрики сервиса в формате Prometheus | `200` |
| `POST /predict` | Предсказание для одного клиента ([пример](examples/request.json)) → `churn_probability`, `churn`, `threshold`, `model_version` | `200`, `422`, `503` |
| `POST /predict/batch` | Батч-предсказание (`items`, от 1 до 1000 клиентов) → `predictions`, `count` | `200`, `422`, `503` |
| `POST /explain` | Топ-5 вкладов признаков (`top_features`, `method`: `linear_contribution` / `global_importance`) | `200`, `422`, `503` |
| `POST /reload` | Перезагрузка модели из реестра/фолбэка без рестарта процесса | `200`, `503` |

**Производительность (100 объектов):** 100 одиночных `POST /predict` — **0.453 с**, один `POST /predict/batch` на 100 записей — **0.011 с** (**42× быстрее**). Разница за счёт накладных расходов на 100 HTTP/JSON-обработок и сборок `DataFrame` против одного векторизованного расчёта.

## Docker (11-docker)

Сборка и запуск: `make docker-build`, `make docker-run` (монтирует `./models:/app/models:ro`, работает от `appuser`, пересборка после правки кода — ~0.4 с).

- **Digest базового образа:** `python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34`. Размен: сборка полностью воспроизводима, но патчи безопасности ОС не приедут сами — digest нужно обновлять вручную или через Dependabot.
- **Оптимизация:** контекст без `.dockerignore` — `1.3 ГБ` → с `.dockerignore` — `124 КБ`; `python:3.11-slim` + multi-stage + `docker/requirements-service.txt` — слой зависимостей `433 МБ` (content size `162 МБ`) → после удаления `tests/` и `__pycache__` — слой `271 МБ`, распакованный образ ~`401 МБ` (content size `118 МБ`).
- **`docker history`:** самый тяжёлый слой — `COPY /install /usr/local` (`271 МБ`), т.к. содержит нативные бинарные библиотеки `scipy`, `pandas`, `scikit-learn` и `numpy`.
- **Скан Trivy (`HIGH,CRITICAL`):** `0 CRITICAL`; в Python — `2 HIGH` (`jaraco.context`, `wheel` из системного `pip`/`setuptools`, сервисом в рантайме не используются); в Debian 13.8 — `60 HIGH` (системные библиотеки базового образа, закрываются плановым обновлением digest).

## Стенд docker-compose (12-compose-stack)

Запуск: скопировать `.env.example` в `.env`, затем `make up` / `make down` (`down -v` удаляет тома). Сервисы: API (`:8000`), MLflow (`:5001`), MinIO (`:9000` / `:9001`), Postgres (`5432`, только внутри сети), `minio-init` (автосоздание бакета `mlflow`).

```mermaid
flowchart LR
  Host["Хост / Клиент"] -->|:8000| API["api (FastAPI, 512M)"]
  Host -->|:5001| MLflow["mlflow (512M)"]
  Host -->|:9001| MinIO["minio (256M)"]
  API -->|http://mlflow:5000| MLflow
  API -.->|ro mount| Models[("./models")]
  MLflow -->|postgresql://postgres:5432| PG["postgres (256M)"]
  MLflow -->|http://minio:9000| MinIO
  Init["minio-init (128M)"] -->|mc mb mlflow| MinIO
  PG --> PGVol[("pgdata")]
  MinIO --> MinVol[("miniodata")]
```

**Отказоустойчивость:** при `docker compose stop mlflow` сервис продолжает отвечать `200` на `/predict` (модель в памяти), а при `/reload` переключается на локальный фолбэк `local:logreg@ac1275e`; после возврата `mlflow` и `/reload` снова грузит `registry:churn-classifier@champion:v1`.

## Релизы (13-cd-and-releases)

Запуск опубликованного образа одной строкой:

```bash
docker run --rm -p 8000:8000 ghcr.io/m5tshift/mlops-course:1.0.0
```

- **Выпуск:** пуш тега `vX.Y.Z` запускает [.github/workflows/cd.yml](.github/workflows/cd.yml) — обучение модели, гейт на размер, проверку `/health`, публикацию в GHCR и сборку SBOM.
- **SemVer:** `MAJOR` — ломающее изменение API, `MINOR` — обратно совместимые возможности, `PATCH` — фиксы.
- **Откат образа:** переключение на предыдущий тег.
- **Если в проде образ `v1.2.0` и модель `v7`, а модель деградировала:** откатываем только модель в MLflow Registry. **Почему:** версия образа отвечает за код и контракт API и они исправны, а версия модели за качество предсказаний.

## Мониторинг (14-service-monitoring)

В `docker/docker-compose.yml` добавлены Prometheus (`:9090`) и Grafana (`:3000`, `admin`/`admin`) с автопровижинингом дашборда из 6 панелей (`monitoring/grafana/dashboards/churn-service.json`) и 5 правилами алертов (`monitoring/alerts.yml`).
- Метрики `GET /metrics`: `prediction_requests_total`, `prediction_latency_seconds`, `prediction_probability`, `model_loaded`.
- SLO, бюджет ошибок и регламент дежурного: [docs/slo.md](docs/slo.md), [docs/runbook.md](docs/runbook.md).
- Нагрузочный эксперимент (одиночные vs батч по 100): у одиночных запросов p95 на 1 запрос ниже (~5 мс), но 100 штук суммарно занимают ~0.45 с; у батча по 100 latency одного запроса выше (~11 мс), зато пропускная способность в ~40× выше за счёт векторизации.

## Мониторинг данных и дрейф (15-data-drift)

Запуск отчёта: `make drift` → `reports/drift.html` (для человека) и `reports/drift.json` (для автоматики).
- На дрейфовых данных (`fresh.csv`, `n=5000`) Evidently выявил дрейф 4 колонок (`internet_service`, `monthly_charges`, `num_support_calls`, `total_charges`), ROC-AUC упал с `0.8075` до `0.7882`, медиана предсказаний сдвинулась с `0.1444` до `0.2688`. На `train` vs `val` дрейф не обнаружен (`0 / 11`).
- В `src/evaluate.py` добавлен сегментный гейт (`min_roc_auc_segment: 0.70` для срезов `> 200` строк) и отчёт [reports/SEGMENTS.md](reports/SEGMENTS.md); подробности и таблица деградации — в [reports/DRIFT.md](reports/DRIFT.md), регламент реакции — в [docs/runbook.md](docs/runbook.md).

## Что сделано

- Реализованы подготовка данных, заполнение пропусков и стратифицированное разбиение на train/val/test.
- Собран Pipeline с обработкой числовых и категориальных признаков и обучением выбранной модели.
- Сравнены три алгоритма; результаты и разбор F1 записаны в [отчёте об экспериментах](reports/EXPERIMENTS.md).
- Настроены pre-commit и Ruff для автоматической проверки и форматирования кода.
- Изменения оформляются через ветки и Pull Request; добавлен `.env.example`, данные и модели исключены из Git.

## Правила проекта

1. **Никаких абсолютных путей.** Только `src.config.resolve()`.
2. **Никаких магических чисел в коде.** Всё числовое — в `params.yaml`.
3. **Данные и модели не коммитятся в Git.** С занятия 4 — в DVC.
4. **Секреты — только через переменные окружения.** `.env` уже в `.gitignore`.
5. **Работа идёт через ветки и Pull Request.** С занятия 2.

## План и материалы курса

Все ссылки ведут в репозиторий преподавателя.

### План и задания

- [Тематический план](https://github.com/alsu124/mlops-deploy-course/blob/main/docs/syllabus.md) — темы и ожидаемые результаты всех 18 занятий.
- [Дорожная карта](https://github.com/alsu124/mlops-deploy-course/blob/main/docs/course-roadmap.md) — работа на занятиях, домашние задания и этапы проекта.
- [Методички занятий](https://github.com/alsu124/mlops-deploy-course/tree/main/lessons) — пошаговые задания и чек-листы в файлах `handout.md`.
- [Конспекты теории](https://github.com/alsu124/mlops-deploy-course/blob/main/docs/theory/README.md) — что читать перед практикой.

### Работа над проектом

- [Памятка студента](https://github.com/alsu124/mlops-deploy-course/blob/main/docs/student-guide.md) — организация работы и правила курса.
- [Быстрый старт](https://github.com/alsu124/mlops-deploy-course/blob/main/docs/quick-start.md) — структура проекта и основные команды.
- [Настройка окружения по ОС](https://github.com/alsu124/mlops-deploy-course/blob/main/SETUP_BY_OS.md) — установка инструментов на macOS, Windows и Linux.
- [Руководство по Git](https://github.com/alsu124/mlops-deploy-course/blob/main/STUDENT_GIT_GUIDE.md) — ветки, PR и ревью.
- [Шпаргалка Git](https://github.com/alsu124/mlops-deploy-course/blob/main/GIT_CHEATSHEET.md) — команды для повседневной работы.
- [Решение типичных проблем](https://github.com/alsu124/mlops-deploy-course/blob/main/docs/troubleshooting-guide.md) — помощь при ошибках.

### Сдача и защита

- [Как сдавать проект](https://github.com/alsu124/mlops-deploy-course/blob/main/HOW_TO_SUBMIT_LABS.md) — порядок сдачи и итоговой защиты.
- [Критерии оценки](https://github.com/alsu124/mlops-deploy-course/blob/main/docs/assessment.md) — требования к зачёту и чек-лист защиты.
