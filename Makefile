# Будет расти по ходу курса. Правило: команду, которую приходится
# вспоминать по истории терминала, оформляем целью здесь.
.PHONY: help install check data prepare train eval pipeline leaderboard promote serve docker-build docker-run up down drift test lint

PY := python

help:            ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:         ## Установить зависимости
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

check:           ## Проверить окружение
	$(PY) -m src.smoke_check

data:            ## Сгенерировать сырой датасет
	$(PY) -m src.data.generate

prepare:         ## Подготовить train/val/test
	$(PY) -m src.data.prepare

train:           ## Обучить модель
	$(PY) -m src.train

eval:            ## Проверить модель на тесте и применить порог качества
	$(PY) -m src.evaluate

pipeline:        ## Воспроизвести пайплайн
	dvc repro

leaderboard:     ## Собрать таблицу лидеров из MLflow
	$(PY) scripts/leaderboard.py

promote:         ## Сравнить кандидата с champion и выполнить промоут
	$(PY) scripts/promote.py

serve:           ## Запустить инференс-сервис локально
	uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload

docker-build:    ## Собрать Docker-образ сервиса
	docker build -f docker/Dockerfile -t churn-service:local .

docker-run:      ## Запустить контейнер с монтированием models/
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models:ro churn-service:local

up:              ## Поднять локальный стенд (docker-compose)
	docker compose -f docker/docker-compose.yml --env-file .env up -d

down:            ## Погасить локальный стенд (тома сохраняются)
	docker compose -f docker/docker-compose.yml --env-file .env down

drift:           ## Сформировать отчёт о дрейфе данных (Evidently)
	$(PY) -m src.data.generate --drift --out data/raw/fresh.csv --n 5000
	$(PY) -m src.monitoring.drift --current data/raw/fresh.csv

test:            ## Прогнать тесты
	pytest

lint:            ## Проверить стиль
	ruff check src tests
