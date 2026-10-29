"""Small neural networks for the location models."""

import torch.nn as nn


class Mlp(nn.Module):
    """Fully connected network: input -> hidden layers (ReLU, optional dropout) -> output."""

    def __init__(self, input_dim, output_dim, hidden=(128, 64), dropout=0.0):
        super().__init__()
        layers, width = [], input_dim
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            width = size
        layers.append(nn.Linear(width, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
