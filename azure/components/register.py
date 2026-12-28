"""Pipeline step 3: register the best model, if it beats the latest registered version.

Both models play fresh games against the last training config. The win rates of the training run
are not used for this: the best of many evaluations overstates the strength of a model.
"""
import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import torch
from mlflow.models import ModelSignature
from mlflow.types.schema import Schema, TensorSpec

from player.model import DQNetwork
from trainer import win_rate


def latest_version(client, name):
    """Highest registered version number of the model, or None if there is none."""
    versions = client.search_model_versions(f"name='{name}'")
    return max((int(version.version) for version in versions), default=None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--best", required=True, help="output folder of the against_self step")
    parser.add_argument("--model-name", default="confort")
    parser.add_argument("--git-commit", default="unknown")
    parser.add_argument("--min-improvement", type=float, default=2.0,
                        help="games won per 100 by which the registered version must be beaten")
    parser.add_argument("--eval-games", type=int, default=2000)
    args = parser.parse_args()

    model = DQNetwork()
    model.load_state_dict(torch.load(os.path.join(args.best, "model.pt"), map_location="cpu"))
    model.eval()
    with open(os.path.join(args.best, "result.json")) as file:
        result = json.load(file)

    client = mlflow.MlflowClient()
    result["eval_win_rate"] = win_rate(model, args.eval_games)
    current = latest_version(client, args.model_name)
    if current is not None:
        registered = mlflow.pytorch.load_model(f"models:/{args.model_name}/{current}", map_location="cpu")
        current_rate = win_rate(registered.float(), args.eval_games)
        mlflow.log_metrics({"win_rate_candidate": result["eval_win_rate"], "win_rate_registered": current_rate})
        comparison = (f"new model wins {result['eval_win_rate']} of 100, "
                      f"{args.model_name} version {current} wins {current_rate}")
        if result["eval_win_rate"] < current_rate + args.min_improvement:
            print(f"Not registered: {comparison}")
            return
        print(f"Improved: {comparison}")

    signature = ModelSignature(
        inputs=Schema([TensorSpec(np.dtype(np.float32), (-1, 1, 8, 8))]),
        outputs=Schema([TensorSpec(np.dtype(np.float32), (-1, 8))]))
    info = mlflow.pytorch.log_model(
        model, "model",
        registered_model_name=args.model_name,
        signature=signature,
        code_paths=[str(Path(__file__).resolve().parents[2] / "player")],
        pip_requirements=["torch==2.12.1", "numpy==2.4.6"])

    tags = {**result, "git_commit": args.git_commit}
    for name, value in tags.items():
        client.set_model_version_tag(args.model_name, info.registered_model_version, name, str(value))
    print(f"Registered {args.model_name} version {info.registered_model_version}: {tags}")


if __name__ == "__main__":
    main()
