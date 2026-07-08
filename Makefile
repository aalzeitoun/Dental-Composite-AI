.PHONY: install test evaluate docker-build docker-test docker-evaluate

install:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev]"

test:
	python -m pytest

evaluate:
	dental-evaluate --input data/raw/original_dataset.csv --out reports/leak_free_validation

docker-build:
	docker build -t dental-composite-ai .

docker-test:
	docker run --rm dental-composite-ai

docker-evaluate:
	docker run --rm dental-composite-ai dental-evaluate --input data/raw/original_dataset.csv --out reports/leak_free_validation
