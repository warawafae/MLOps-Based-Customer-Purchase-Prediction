AWS_REGION ?= eu-north-1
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
	find src tests -type d -name __pycache__ -exec rm -rf {} +
api:
	uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000

api-dev:
	uv run uvicorn src.api.main:app --reload
# AWS and Terraform tools

check-tools:
	@command -v aws >/dev/null 2>&1 && aws --version || echo "AWS CLI not installed"
	@command -v terraform >/dev/null 2>&1 && terraform version || echo "Terraform not installed"
	@docker --version
install-aws-cli:
	curl -fsSL https://awscli.amazonaws.com/v2/install.sh | bash

install-terraform:
	sudo apt-get update
	sudo apt-get install -y wget gpg
	wget -O - https://apt.releases.hashicorp.com/gpg | sudo gpg --dearmor -o /usr/share/keyrings/hashicorp-archive-keyring.gpg
	echo "deb [arch=$$(dpkg --print-architecture) signed-by=/usr/share/keyrings/hashicorp-archive-keyring.gpg] https://apt.releases.hashicorp.com $$(grep -oP '(?<=UBUNTU_CODENAME=).*' /etc/os-release || lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/hashicorp.list
	sudo apt-get update
	sudo apt-get install -y terraform

install-tools: install-aws-cli install-terraform
# AWS configuration
configure-aws-region:
	aws configure set region $(AWS_REGION)
	aws configure list
# AWS authentication

aws-login:
	aws login

aws-identity:
	aws sts get-caller-identity

docker-check:
	docker info

# Lifecycle shortcuts
.PHONY: pipeline validate gate promote rollback drift probe feedback
pipeline:
	uv run dvc repro

validate:
	uv run python -m src.data.validate

gate:
	uv run python -m src.models.quality_gate

promote:
	uv run python -m src.models.promote

rollback:
	uv run python -m src.models.rollback

drift:
	uv run python -m src.monitoring.drift --scenario stable
	uv run python -m src.monitoring.drift --scenario degraded

probe:
	uv run python -m src.monitoring.probe --scenario stable
	uv run python -m src.monitoring.probe --scenario degraded
	uv run python -m src.monitoring.probe --scenario broken_client

feedback:
	uv run python -m src.monitoring.feedback collect --scenario degraded
	uv run python -m src.monitoring.feedback evaluate --scenario degraded
