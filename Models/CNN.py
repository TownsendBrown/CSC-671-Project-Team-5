import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, n_classes=6):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(9, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.layers(x)
