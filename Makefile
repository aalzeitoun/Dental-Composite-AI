.PHONY: test evaluate validate eda docker-build docker-test docker-validate docker-eda clean

test:
	python -m pytest

evaluate:
	dental-evaluate

validate:
	dental-validate

eda:
	dental-eda

docker-build:
	docker build -t dental-composite-ai .

docker-test:
	docker run --rm dental-composite-ai

docker-validate:
	docker run --rm dental-composite-ai dental-validate

docker-eda:
	docker run --rm dental-composite-ai dental-eda

clean:
	rm -rf .pytest_cache src/*.egg-info src/dental_ai/__pycache__ tests/__pycache__
