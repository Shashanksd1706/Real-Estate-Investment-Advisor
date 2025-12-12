# src/train.py
import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from typing import Tuple

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score
)

from xgboost import XGBClassifier, XGBRegressor

from src.utils import load_data
from src.preprocessing import clean_and_engineer, build_preprocessing_pipeline

CLASS_MODEL_PATH = "models/classification_model.pkl"
REG_MODEL_PATH = "models/regression_model.pkl"

def train_classification_pipeline(X_train, X_test, y_train, y_test, preprocessor) -> Tuple[Pipeline, dict]:
    clf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            use_label_encoder=False,
            eval_metric="logloss",
            n_jobs=-1,
            tree_method="hist"
        ))
    ])

    clf_pipeline.fit(X_train, y_train)
    preds = clf_pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0))
    }

    return clf_pipeline, metrics

def train_regression_pipeline(X_train, X_test, y_train, y_test, preprocessor) -> Tuple[Pipeline, dict]:
    reg_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("reg", XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            n_jobs=-1,
            tree_method="hist"
        ))
    ])

    reg_pipeline.fit(X_train, y_train)
    preds = reg_pipeline.predict(X_test)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds))
    }

    return reg_pipeline, metrics

def main(data_path="data/india_housing_prices.csv"):
    print("Loading data...")
    df = load_data(data_path)
    df = clean_and_engineer(df)

    # Build preprocessor based on available columns
    preprocessor, features = build_preprocessing_pipeline(df)
    print("Using features:", features)

    # Prepare data
    X = df[features]
    y_class = df["Good_Investment"]
    y_reg = df["Future_Price_5Y"].astype(float)

    # split once and reuse same split for both
    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42
    )

    # MLflow experiment
    mlflow.set_experiment("RealEstate_FullPipeline")
    with mlflow.start_run(run_name="unified_train"):

        # Classification
        print("Training classification model...")
        clf_model, clf_metrics = train_classification_pipeline(
            X_train, X_test, y_class_train, y_class_test, preprocessor
        )
        print("Classification metrics:", clf_metrics)
        mlflow.log_metrics({f"class_{k}": v for k, v in clf_metrics.items()})
        mlflow.sklearn.log_model(clf_model, "classification_model")
        os.makedirs(os.path.dirname(CLASS_MODEL_PATH), exist_ok=True)
        joblib.dump(clf_model, CLASS_MODEL_PATH)

        # Regression
        print("Training regression model...")
        reg_model, reg_metrics = train_regression_pipeline(
            X_train, X_test, y_reg_train, y_reg_test, preprocessor
        )
        print("Regression metrics:", reg_metrics)
        mlflow.log_metrics({f"reg_{k}": v for k, v in reg_metrics.items()})
        mlflow.sklearn.log_model(reg_model, "regression_model")
        os.makedirs(os.path.dirname(REG_MODEL_PATH), exist_ok=True)
        joblib.dump(reg_model, REG_MODEL_PATH)

        # Log used features
        mlflow.log_param("features_used", ",".join(features))
        print("Training complete. Models saved to:", CLASS_MODEL_PATH, REG_MODEL_PATH)

if __name__ == "__main__":
    main()
