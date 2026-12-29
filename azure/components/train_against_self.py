"""Pipeline step 2: training against itself until the win rate against the starting model drops."""
import argparse
import json
import os

import mlflow
import torch

from registry import register_model
from trainer import MAX_DROP, PATIENCE, Trainer, train_against_self

# Far beyond EPS_DECAY, so that a model without checkpoint does not start with random moves again
TRAINED_STEPS = 1_000_000


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="output folder of the bootstrapping step")
    source.add_argument("--initial-model", help="registered MLflow model to continue from")
    parser.add_argument("--reinforced", required=True, help="output folder")
    parser.add_argument("--git-commit", default="unknown")
    parser.add_argument("--max-epochs", type=int, default=5000)
    parser.add_argument("--max-drop", type=float, default=MAX_DROP)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--eval-openings", type=int, default=100)
    parser.add_argument("--games-per-epoch", type=int, default=100)
    args = parser.parse_args()

    trainer = Trainer()
    if args.checkpoint:
        trainer.load(os.path.join(args.checkpoint, "checkpoint.pt"))
    else:
        model = mlflow.pytorch.load_model(args.initial_model, map_location="cpu")
        trainer.load_model(model.float().state_dict())
        trainer.player.steps_done = TRAINED_STEPS

    os.makedirs(args.reinforced, exist_ok=True)
    path = os.path.join(args.reinforced, "model.pt")
    result = train_against_self(
        trainer,
        save_model=lambda model: torch.save(model.state_dict(), path),
        max_epochs=args.max_epochs, max_drop=args.max_drop, patience=args.patience,
        eval_openings=args.eval_openings, games_per_epoch=args.games_per_epoch,
        log=lambda metrics, step: mlflow.log_metrics(metrics, step=step))

    with open(os.path.join(args.reinforced, "result.json"), "w") as file:
        json.dump(result, file)

    if result["saved_epoch"] is None:
        print("No epoch did as well as the starting model, so no reinforced model is registered")
    else:
        register_model(torch.load(path, map_location="cpu"),
                       {"stage": "reinforced", "git_commit": args.git_commit, **result})


if __name__ == "__main__":
    main()
