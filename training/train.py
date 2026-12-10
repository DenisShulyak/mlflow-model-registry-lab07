import argparse
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch"]
MODEL_NAME = "titanic-fare"
DATA = Path(__file__).parent / "data" / "titanic_train.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("architecture", choices=["linear", "ridge"])
    parser.add_argument("--csv", type=Path, default=DATA)
    parser.add_argument("--local", type=Path, help="Сохранить модель для образа v3.0")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    names = {name.lower(): name for name in [*FEATURES, "Fare"]}
    data = data.rename(columns=lambda name: names.get(name.strip().lower(), name))
    data = data.dropna(subset=["Pclass", "Sex", "SibSp", "Parch", "Fare"])
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    x_train, x_test = train[FEATURES], test[FEATURES]

    estimator = LinearRegression() if args.architecture == "linear" else Ridge(alpha=10.0)
    preprocessing = ColumnTransformer([
        ("age", SimpleImputer(strategy="median"), ["Age"]),
        ("sex", OneHotEncoder(handle_unknown="ignore"), ["Sex"]),
    ], remainder="passthrough")
    model = make_pipeline(preprocessing, estimator)
    model.fit(x_train, train["Fare"])
    predictions = model.predict(x_test)
    metrics = {
        "mae": mean_absolute_error(test["Fare"], predictions),
        "rmse": root_mean_squared_error(test["Fare"], predictions),
        "r2": r2_score(test["Fare"], predictions),
    }
    print(metrics)
    if args.local:
        with args.local.open("wb") as stream:
            pickle.dump(model, stream)
        return

    mlflow.set_experiment("titanic-fare-comparison")
    with mlflow.start_run(run_name=type(estimator).__name__):
        mlflow.log_params({
            "architecture": type(estimator).__name__,
            "test_size": 0.2,
            "split_random_state": 42,
            "train_rows": len(train),
            "test_rows": len(test),
            **estimator.get_params(),
        })
        logged = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            signature=infer_signature(x_train, model.predict(x_train)),
            input_example=x_train.dropna().head(5),
            serialization_format="cloudpickle",
        )
        mlflow.log_metrics(metrics, model_id=logged.model_id)
        print(f"Registered model version: {logged.registered_model_version}")


if __name__ == "__main__":
    main()
