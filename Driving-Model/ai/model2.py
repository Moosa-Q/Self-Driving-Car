import torch
import torch.nn as nn


class MyNetwork(nn.Module):

    def __init__(self, input_size=8, hidden1_size=32, hidden2_size=16, output_size=5):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden1_size),
            nn.ReLU(),
            nn.Linear(hidden1_size, hidden2_size),
            nn.ReLU(),
            nn.Linear(hidden2_size, output_size),
        )

    def forward(self, x):

        return self.network(x)