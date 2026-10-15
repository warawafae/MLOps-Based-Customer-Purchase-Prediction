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
	dvc repro

dvc-status:
	dvc status

dvc-push:
	dvc push

dvc-pull:
	dvc pull

clean:
	rm -rf __pycache__
