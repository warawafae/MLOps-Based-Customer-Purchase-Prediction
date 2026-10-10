install:
	uv pip install -r requirements.txt

test:
	uv run pytest -q

prepare:
	python -m src.data.prepare

split:
	python -m src.data.split

train:
	python -m src.models.train

evaluate:
	python -m src.models.evaluate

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