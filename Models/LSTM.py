import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, n_classes=6, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=9, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x.transpose(1, 2))
        return self.fc(hidden[-1])
