import shutil
from pathlib import Path
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
version = mlflow.MlflowClient().get_model_version_by_alias("breast-cancer", "champion").version

shutil.rmtree("model", ignore_errors=True)  # clear the previous export
mlflow.artifacts.download_artifacts(f"models:/breast-cancer/{version}", dst_path="model")
Path("model/version.txt").write_text(str(version))
print(f"Exported version {version} to model/")
