"""Pipeline step 1: fixed-length training against the configured opponent mixes."""
import argparse
import os

import mlflow

from trainer import EPOCHS_PER_PHASE, GAMES_PER_EPOCH, Trainer, train_bootstrapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="output folder")
    parser.add_argument("--epochs-per-phase", type=int, default=EPOCHS_PER_PHASE)
    parser.add_argument("--games-per-epoch", type=int, default=GAMES_PER_EPOCH)
    args = parser.parse_args()

    trainer = Trainer()
    train_bootstrapping(trainer, args.epochs_per_phase, args.games_per_epoch,
                     log=lambda metrics, step: mlflow.log_metrics(metrics, step=step))

    os.makedirs(args.checkpoint, exist_ok=True)
    trainer.save(os.path.join(args.checkpoint, "checkpoint.pt"))


if __name__ == "__main__":
    main()
