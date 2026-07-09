.PHONY: test evaluate validate docker-build docker-test docker-validate clean

test:
	python -m pytest

evaluate:
	dental-evaluate

validate:
	dental-validate

docker-build:
	docker build -t dental-composite-ai .

docker-test:
	docker run --rm dental-composite-ai

docker-validate:
	docker run --rm dental-composite-ai dental-validate

clean:
	rm -rf .pytest_cache src/*.egg-info src/dental_ai/__pycache__ tests/__pycache__
