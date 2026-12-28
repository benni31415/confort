"""Pipeline step 2: training against itself until the win rate against the last training config drops."""
import argparse
import json
import os

import mlflow
import torch

from trainer import Trainer, train_against_self

# Far beyond EPS_DECAY, so that a model without checkpoint does not start with random moves again
TRAINED_STEPS = 1_000_000


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="output folder of the bootstrapping step")
    source.add_argument("--initial-model", help="registered MLflow model to continue from")
    parser.add_argument("--best", required=True, help="output folder")
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--max-drop", type=float, default=10.0)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-games", type=int, default=500)
    parser.add_argument("--baseline-games", type=int, default=1000)
    parser.add_argument("--games-per-epoch", type=int, default=100)
    args = parser.parse_args()

    trainer = Trainer()
    if args.checkpoint:
        trainer.load(os.path.join(args.checkpoint, "checkpoint.pt"))
    else:
        model = mlflow.pytorch.load_model(args.initial_model, map_location="cpu")
        trainer.load_model(model.float().state_dict())
        trainer.player.steps_done = TRAINED_STEPS

    os.makedirs(args.best, exist_ok=True)
    result = train_against_self(
        trainer,
        save_best=lambda model: torch.save(model.state_dict(), os.path.join(args.best, "model.pt")),
        max_epochs=args.max_epochs, max_drop=args.max_drop, eval_every=args.eval_every,
        eval_games=args.eval_games, baseline_games=args.baseline_games,
        games_per_epoch=args.games_per_epoch,
        log=lambda metrics, step: mlflow.log_metrics(metrics, step=step))

    with open(os.path.join(args.best, "result.json"), "w") as file:
        json.dump(result, file)


if __name__ == "__main__":
    main()
