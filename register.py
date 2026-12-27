import sys
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
max_depth = sys.argv[1]

# newest run that used this max_depth
run = mlflow.search_runs(
    experiment_names=["breast-cancer"],
    filter_string=f"params.max_depth = '{max_depth}'",
    order_by=["start_time DESC"],
).iloc[0]

result = mlflow.register_model(f"runs:/{run.run_id}/model", "breast-cancer")
print(f"max_depth {max_depth} is now version {result.version}")
