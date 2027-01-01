
import os
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "params.yaml") as f:
    params = yaml.safe_load(f)

TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ticket-router-fde")

def main():
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train, y_train = train_df["text"], train_df["queue"]
    X_test, y_test = test_df["text"], test_df["queue"]

    config = params["train"]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=config["max_features"],
            ngram_range=(config["ngram_min"], config["ngram_max"]),
            sublinear_tf=True
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            random_state=config["random_state"],
            n_jobs=-1
        ))
    ])

    with mlflow.start_run(run_name="tfidf-random-forest"):
        mlflow.log_params(config)
        mlflow.log_param("training_records", len(train_df))
        mlflow.log_param("testing_records", len(test_df))

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
            "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
            "f1_score": f1_score(y_test, predictions, average="weighted", zero_division=0)
        }
        mlflow.log_metrics(metrics)

        print("\nModel evaluation:")
        for name, value in metrics.items():
            print(f"{name}: {value}")
        print("\nClassification report:")
        print(classification_report(y_test, predictions))

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / "ticket_router_model.pkl"
        joblib.dump(model, model_path)

        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.sklearn.log_model(
            sk_model=model,
            name="ticket-router-model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        print("\nModel saved:", model_path)
        print("MLflow tracking URI:", TRACKING_URI)

if __name__ == "__main__":
    main()
