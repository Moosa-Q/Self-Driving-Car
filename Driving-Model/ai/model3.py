import torch
import torch.nn as nn


class MyNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        # 8 inputs -> 32 -> 32 -> 5 outputs
        # The outputs are Q-values (one per action), so there is
        # deliberately no activation on the final layer.
        self.network = nn.Sequential(

            nn.Linear(8, 32),
            nn.ReLU(),

            nn.Linear(32, 32),
            nn.ReLU(),

            nn.Linear(32, 5)

        )

    def forward(self, x):

        return self.network(x)