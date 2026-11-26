import torch.nn as nn


# Adapted from ClassResources/mlp_xor.ipynb.
class MLP(nn.Module):
    def __init__(self, num_features=561, num_classes=6, hidden_sizes=(30, 20)):
        super().__init__()
        layers = []
        input_size = num_features
        for hidden_size in hidden_sizes:
            layers.extend([nn.Linear(input_size, hidden_size), nn.Sigmoid()])
            input_size = hidden_size
        layers.append(nn.Linear(input_size, num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
