from torch import nn

class DQLinearBlock(nn.Module):

    def __init__(self, in_dim, out_dim, dropout_rate=0.2):
        super(DQLinearBlock, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.batch_norm = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = self.linear(x)
        x = nn.functional.relu(self.batch_norm(x))
        return self.dropout(x)


class DQNetwork(nn.Module):

    def __init__(self, n_actions=8, dropout_conv=0.15, dropout_linear=0.2):
        super(DQNetwork, self).__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4)
        # Convolution output: (8-3)x(8-3)x32
        self.bn_conv = nn.BatchNorm2d(32)
        self.dropout_conv = nn.Dropout(dropout_conv)

        self.linear1 = DQLinearBlock(800, 256, dropout_rate=dropout_linear)
        self.linear2 = DQLinearBlock(256, 128, dropout_rate=dropout_linear)
        self.linear_final = nn.Linear(128, n_actions, bias=False)
        self.double()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn_conv(x)
        x = nn.functional.relu(x)
        x = self.dropout_conv(x)

        x = x.reshape(x.shape[0], x.shape[1]*x.shape[2]*x.shape[3])
        x = self.linear1(x)
        x = self.linear2(x)

        return self.linear_final(x)