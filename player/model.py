import torch
from torch import nn

class DQLinearBlock(nn.Module):

    def __init__(self, in_dim, out_dim):
        super(DQLinearBlock, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.batch_norm = nn.BatchNorm1d(out_dim)

    def forward(self, x):
        x = self.linear(x)
        return nn.functional.relu(self.batch_norm(x))


class DQNetwork(nn.Module):
    """Predicts one value per column for boards of shape (N, 1, 8, 8) with entries -1, 0 and 1."""

    def __init__(self, n_actions=8):
        super(DQNetwork, self).__init__()
        self.conv = nn.Conv2d(in_channels=2, out_channels=32, kernel_size=4)
        # Convolution output: (8-3)x(8-3)x32
        self.bn_conv = nn.BatchNorm2d(32)

        self.linear1 = DQLinearBlock(800, 256)
        self.linear2 = DQLinearBlock(256, 128)
        self.linear_final = nn.Linear(128, n_actions, bias=False)

    def forward(self, x):
        # Own coins and opponent coins as separate planes
        x = torch.cat([x.clamp(min=0), (-x).clamp(min=0)], dim=1)
        x = self.conv(x)
        x = self.bn_conv(x)
        x = nn.functional.relu(x)

        x = x.reshape(x.shape[0], x.shape[1]*x.shape[2]*x.shape[3])
        x = self.linear1(x)
        x = self.linear2(x)

        return self.linear_final(x)