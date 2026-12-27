import sys
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
version = sys.argv[1]

client = mlflow.MlflowClient()
client.set_registered_model_alias("breast-cancer", "champion", version)
print(f"champion is now version {version}")
