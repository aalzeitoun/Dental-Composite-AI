.PHONY: test evaluate validate eda feature-select benchmark docker-build docker-test docker-validate docker-eda docker-feature-select docker-benchmark uncertainty docker-uncertainty interpret docker-interpret clean

test:
	python -m pytest

evaluate:
	dental-evaluate

validate:
	dental-validate

eda:
	dental-eda

feature-select:
	dental-feature-select

benchmark:
	dental-benchmark

uncertainty:
	dental-uncertainty

interpret:
	dental-interpret

docker-build:
	docker build -t dental-composite-ai .

docker-test:
	docker run --rm dental-composite-ai

docker-validate:
	docker run --rm dental-composite-ai dental-validate

docker-eda:
	docker run --rm dental-composite-ai dental-eda

docker-feature-select:
	docker run --rm dental-composite-ai dental-feature-select

docker-benchmark:
	docker run --rm dental-composite-ai dental-benchmark

docker-uncertainty:
	docker run --rm dental-composite-ai dental-uncertainty

docker-interpret:
	docker run --rm dental-composite-ai dental-interpret

clean:
	rm -rf .pytest_cache src/*.egg-info src/dental_ai/__pycache__ tests/__pycache__
