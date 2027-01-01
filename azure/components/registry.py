"""Registration of models as versions of the MLflow model, tagged with their training stage."""
from pathlib import Path

import mlflow
import numpy as np
from mlflow.models import ModelSignature
from mlflow.types.schema import Schema, TensorSpec

from player.model import DQNetwork

MODEL_NAME = "confort"


def register_model(state_dict, tags, artifact_path="model"):
    """Registers the weights as a new version. tags must contain "stage".

    Each version registered in the same run needs its own artifact_path, or it replaces the files
    of the earlier one.
    """
    model = DQNetwork()
    model.load_state_dict(state_dict)
    model.eval()
    signature = ModelSignature(
        inputs=Schema([TensorSpec(np.dtype(np.float32), (-1, 1, 8, 8))]),
        outputs=Schema([TensorSpec(np.dtype(np.float32), (-1, 8))]))
    info = mlflow.pytorch.log_model(
        model, artifact_path,
        registered_model_name=MODEL_NAME,
        signature=signature,
        code_paths=[str(Path(__file__).resolve().parents[2] / "player")],
        pip_requirements=["torch==2.12.1", "numpy==2.4.6"])

    client = mlflow.MlflowClient()
    for name, value in tags.items():
        client.set_model_version_tag(MODEL_NAME, info.registered_model_version, name, str(value))
    print(f"Registered {MODEL_NAME} version {info.registered_model_version}: {tags}")
