"""Rollback: put the previous version back in production (champion <-> previous)."""
import sys

import yaml
from mlflow import MlflowClient

from src.models.promote import CHAMPION, PREVIOUS, get_version_by_alias, log_decision


def main():
    with open("params.yaml") as f:
        name = yaml.safe_load(f)["registry"]["model_name"]

    client = MlflowClient()
    champion = get_version_by_alias(client, name, CHAMPION)
    previous = get_version_by_alias(client, name, PREVIOUS)
    if champion is None or previous is None:
        entry = log_decision({"action": "rollback_refused", "model": name,
                              "reason": "There is no champion or no previous version to go back to."})
        print(entry["reason"])
        sys.exit(1)

    # Swap: the previous version becomes champion, the old champion is kept as 'previous'
    client.set_registered_model_alias(name, CHAMPION, previous.version)
    client.set_registered_model_alias(name, PREVIOUS, champion.version)
    entry = log_decision({
        "action": "rollback", "model": name, "version": previous.version,
        "champion_before": champion.version, "champion_after": previous.version,
        "reason": f"Rolled back from version {champion.version} to version {previous.version}.",
    })
    print("\n===== ROLLBACK =====")
    print(f"Champion: version {champion.version} -> version {previous.version}")
    print(entry["reason"])


if __name__ == "__main__":
    main()
