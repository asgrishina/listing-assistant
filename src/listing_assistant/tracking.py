"""Record each training in MLflow. Show the records: mlflow ui --backend-store-uri sqlite:///mlflow.db"""

import mlflow


def record(experiment: str, settings: dict, log: list[dict]) -> None:
    """`log` has one entry for each epoch, for example {"epoch": 1, "val_macro_f1": 0.77}."""
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment)
    with mlflow.start_run():
        mlflow.log_params(settings)
        for entry in log:
            values = {name: value for name, value in entry.items() if name != "epoch"}
            mlflow.log_metrics(values, step=entry["epoch"])
