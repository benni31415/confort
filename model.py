from torch import nn

class DQNetwork(nn.Module):

    def __init__(self, n_actions=8, dropout_conv=0.2, dropout_linear=0.5):
        super(DQNetwork, self).__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=5, kernel_size=4)
        # Convolution output: (8-3)x(8-3)x3
        self.bn_conv = nn.BatchNorm2d(5)
        self.dropout_conv = nn.Dropout(dropout_conv)
        self.dropout_linear = nn.Dropout(dropout_linear)
        self.linear1 = nn.Linear(125, 96, bias=False)
        self.bn_linear = nn.BatchNorm1d(96)
        self.linear2 = nn.Linear(96, n_actions, bias=False)
        self.double()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn_conv(x)
        x = nn.functional.relu(x)
        x = self.dropout_conv(x)

        x = self.linear1(x.reshape(x.shape[0], x.shape[1]*x.shape[2]*x.shape[3]))
        x = nn.functional.relu(self.bn_linear(x))
        x = self.dropout_linear(x)

        return self.linear2(x)