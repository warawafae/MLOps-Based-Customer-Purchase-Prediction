install:
	uv pip install -r requirements.txt

test:
	uv run pytest -q

prepare:
	uv run python -m src.data.prepare

split:
	uv run python -m src.data.split

train:
	uv run python -m src.models.train

evaluate:
	uv run python -m src.models.evaluate

register:
	uv run python -m src.models.register

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

dvc-repro:
	uv run dvc repro

dvc-status:
	uv run dvc status

dvc-push:
	uv run dvc push

dvc-pull:
	uv run dvc pull

clean:
	rm -rf __pycache__
	find src tests -type d -name __pycache__ -exec rm -rf {}
api:
	uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000

api-dev:
	uv run uvicorn src.api.main:app --reload
