# Release strategy

Two things can change in production, and they are released separately:

| What changes | Where it lives | How it is released | How it is undone |
|---|---|---|---|
| **The model** (a new champion) | MLflow Model Registry, alias `champion` | `make promote`, then restart the service | `make rollback`, then restart the service |
| **The service** (API code, dependencies) | Docker image on GHCR, tag `sha-<commit>` | merge to `main`, then deploy the chosen tag to ECS | deploy the previous tag |

## Principles

1. Nothing reaches production without passing a gate: tests for the code, the data gate and the model gate for the model.
2. Promotion and deployment are **deliberate actions** done by a person, never automatic.
3. Not promoting is a valid outcome, and it is recorded like any other decision.
4. Every decision (promoted, not promoted, refused, rolled back) is appended to `reports/decision_log.jsonl` with its reason.
5. Every release can be undone in minutes, because each version of the model and of the image stays available.

## Releasing a new model

```
change (data, code or params) -> dvc repro
  -> data gate (validate)          stops on bad data
  -> train both models, evaluate
  -> model quality gate            stops if no model meets the thresholds
  -> make promote                  register the accepted model, compare with the champion
        promoted      : champion alias moves, the old champion becomes "previous"
        not promoted  : the new version stays "challenger", the champion is kept
  -> restart the service           the API loads the champion once, at startup
  -> post-release checks
```

**Promotion rule** (`params.yaml`, section `promotion`): the candidate must have an F1 at least 0.01 higher than the champion, and its recall may drop by at most 0.02. The first accepted model becomes the baseline.

**Post-release checks**, after every promotion or rollback:

1. `curl localhost:8000/health` and `/model-info` (check the model alias).
2. One call to `/predict`: the answer must contain the class and the probability.
3. `python -m src.monitoring.probe --scenario stable --save-baseline`: the baseline of the predicted-buyer rate belongs to the model that is serving, so it is saved again after each change of champion.

## Releasing new service code

1. Code changes are merged to `main` only when `ci.yaml` (tests) is green. It also runs on pull requests.
2. `publish-ghcr.yaml` builds the image after CI succeeds and publishes it to GHCR with the tags `latest` and `sha-<commit>`.
3. Deployment to AWS ECS is **manual**: the owner of the service chooses the tag and applies the Terraform configuration (`container_image` variable). The model is not inside the image, because the API downloads the champion from MLflow when it starts.
4. Run the post-release checks above. The public IP of the task changes after a redeployment.

## Rolling back

Choose according to the alert (see the alert tables in the README and `params.yaml`):

| Signal | First check | Action |
|---|---|---|
| Error rate or latency critical in the probe, after a code release | API logs, `/health` | **Service rollback:** deploy the previous image tag |
| Predicted-buyer rate critical in the probe, input drift **critical** | the data source (a broken tag, a new audience) | Fix the data pipeline. Do not roll back the model: it is not the cause |
| Predicted-buyer rate critical, input drift **OK** | feedback report (real performance) | **Model rollback:** `make rollback`, restart the service, repeat the post-release checks |
| Feedback says `ACTION_REQUIRED`, inputs normal | labeled sessions | Retrain with the new labeled data, or roll back until the retraining is done |

- **Model rollback** swaps the aliases `champion` and `previous`. It does not retrain anything and takes seconds, plus the restart. Running it twice goes back to the promoted version.
- **Service rollback** is a new deployment of an older image tag with the same Terraform configuration: `terraform apply -var container_image=ghcr.io/warawafae/purchase-intention-api:sha-<previous>`.
- Restarting without a new image: `aws ecs update-service --cluster purchase-intention-api-cluster --service purchase-intention-api-service --force-new-deployment`.

## Who decides

The person who runs the promotion tells the person who owns the deployment, who chooses the moment and the image tag. The decision journal and the Git history keep the trace.

## Limits

- Promotion, deployment and rollback are manual by design. There is no canary or shadow deployment, and no automatic retraining.
- Traffic and outcomes used to test the monitoring are simulated.
- The Terraform state is local to one machine.
