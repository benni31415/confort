import os

import pandas as pd
import torch

from training.trainer import Trainer, play_game, train_bootstrapping
from training.training_config import training_configurations


def train():
    trainer = Trainer()
    stats = []

    def log(metrics, step):
        stats.append(metrics)
        print(", ".join(f"{name}: {value}" for name, value in metrics.items()))

    train_bootstrapping(trainer, log=log)

    os.makedirs("./stats", exist_ok=True)
    os.makedirs("./weights", exist_ok=True)
    pd.DataFrame(stats).to_csv(r"./stats/training_stats.csv", sep=";")

    print("Current state:")
    for _ in range(5):
        opponent = training_configurations[-1].sample_opponent(invert=True, debug=True)
        print("Started new demo game")
        play_game(trainer.player, opponent, debug=True)
    torch.save(trainer.model.state_dict(), r"./weights/confort.pt")
