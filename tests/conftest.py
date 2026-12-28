import os
import tempfile

# keep test predictions out of the real log
os.environ["PREDICTION_LOG"] = tempfile.mkdtemp() + "/predictions.jsonl"
