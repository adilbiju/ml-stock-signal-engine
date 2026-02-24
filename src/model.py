from __future__ import annotations

from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainedArtifacts:
    pipeline: Pipeline
    report: str


def train_model(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> TrainedArtifacts:
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=500, # Number of trees
                    max_depth=8,
                    min_samples_leaf=5,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1, # Use all CPU cores for training
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    report = classification_report(y_test, preds, target_names=["sell", "hold", "buy"])
    return TrainedArtifacts(pipeline=pipeline, report=report)


def save_model(path: str, pipeline: Pipeline, metadata: dict) -> None:
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, path)


def load_model(path: str) -> tuple[Pipeline, dict]:
    obj = joblib.load(path)
    return obj["pipeline"], obj["metadata"]
