import json
from pathlib import Path

import mlflow
import yaml

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "mlflow.db"
ARTIFACTS_DIR = ROOT / "mlartifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")
exp = mlflow.set_experiment("ticket-router")

client = mlflow.tracking.MlflowClient()
existing = client.search_runs([exp.experiment_id], max_results=5)
if existing:
    print(f"MLflow already seeded with {len(existing)} run(s). Skipping.")
    raise SystemExit(0)

params = yaml.safe_load((ROOT / "params.yaml").read_text())
baseline = json.loads((ROOT / "metrics" / "baseline.json").read_text())
fasttext = json.loads((ROOT / "metrics" / "fasttext.json").read_text())

with mlflow.start_run(run_name="ticketrouter-baseline-tfidf"):
    mlflow.set_tag("stage", "baseline")
    mlflow.log_params({
        "model_type": "tfidf-logreg-baseline",
        "data_source": params["data"]["source"],
        "test_size": params["data"]["test_size"],
        "seed": params["data"]["seed"],
    })
    mlflow.log_metrics({
        k: float(v) for k, v in baseline.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    })
    mlflow.log_artifact(str(ROOT / "metrics" / "baseline.json"), artifact_path="metrics")

with mlflow.start_run(run_name="ticketrouter-fasttext-unweighted-dim50-ng2"):
    mlflow.set_tag("stage", "production")
    mlflow.log_params({
        "data_source": params["data"]["source"],
        "dim": params["train"]["dim"],
        "ngrams": params["features"]["ngrams"],
        "min_count": params["features"]["min_count"],
        "buckets": params["features"]["buckets"],
        "epochs": params["train"]["epochs"],
        "learning_rate": params["train"]["lr"],
        "batch_size": params["train"]["batch_size"],
        "seed": params["train"]["seed"],
        "class_weighting": bool(params["train"].get("class_weighting", False)),
    })
    mlflow.log_metrics({
        k: float(v) for k, v in fasttext.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    })
    mlflow.log_artifact(str(ROOT / "metrics" / "fasttext.json"), artifact_path="metrics")

print("Seeded MLflow with baseline and FastText runs!")
