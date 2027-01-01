"""Pipeline step 1: fixed-length training against the configured opponent mixes."""
import argparse
import os

import mlflow

from registry import register_model
from training.trainer import EPOCHS_PER_PHASE, GAMES_PER_EPOCH, Trainer, train_bootstrapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="output folder")
    parser.add_argument("--epochs-per-phase", type=int, default=EPOCHS_PER_PHASE)
    parser.add_argument("--games-per-epoch", type=int, default=GAMES_PER_EPOCH)
    parser.add_argument("--git-commit", default="unknown")
    args = parser.parse_args()

    trainer = Trainer()
    train_bootstrapping(trainer, args.epochs_per_phase, args.games_per_epoch,
                     log=lambda metrics, step: mlflow.log_metrics(metrics, step=step))

    os.makedirs(args.checkpoint, exist_ok=True)
    # The checkpoint is written first, so that it survives a failing registration
    trainer.save(os.path.join(args.checkpoint, "checkpoint.pt"))
    register_model(trainer.model.state_dict(), {"stage": "bootstrap", "git_commit": args.git_commit})


if __name__ == "__main__":
    main()
