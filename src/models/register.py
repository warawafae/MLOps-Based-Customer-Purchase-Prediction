import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

EXPERIMENT_NAME = "purchase-intention"
REGISTERED_MODEL_NAME = "purchase-intention-model"
ALIAS = "champion"
METRIC = "f1_score"


def get_champion_f1(client: MlflowClient):
    """Return the F1 of the current champion, or None if there is none yet."""
    try:
        mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, ALIAS)
    except MlflowException:
        return None
    return client.get_run(mv.run_id).data.metrics.get(METRIC)


def main():
    client = MlflowClient()

    # Best evaluated run (highest F1), most recent first in case of a tie
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=f"metrics.{METRIC} > 0",
        order_by=[f"metrics.{METRIC} DESC", "attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise RuntimeError("No evaluated run found. Run train and evaluate first.")

    best = runs[0]
    best_f1 = best.data.metrics[METRIC]
    print(f"Best run: {best.info.run_id} (F1 = {best_f1:.4f})")

    champion_f1 = get_champion_f1(client)
    if champion_f1 is not None and best_f1 <= champion_f1:
        print(f"Current champion (F1 = {champion_f1:.4f}) is at least as good. Nothing registered.")
        return

    version = mlflow.register_model(
        model_uri=f"runs:/{best.info.run_id}/model",
        name=REGISTERED_MODEL_NAME,
    )
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, ALIAS, version.version)
    print(f"Registered '{REGISTERED_MODEL_NAME}' version {version.version} with alias '{ALIAS}'")


if __name__ == "__main__":
    main()
