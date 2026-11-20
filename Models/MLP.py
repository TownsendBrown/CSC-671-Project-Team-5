import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, num_features=561, num_classes=6):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(num_features, 30),
            nn.Sigmoid(),
            nn.Linear(30, 20),
            nn.Sigmoid(),
            nn.Linear(20, num_classes),
        )

    def forward(self, x):
        return self.layers(x)
