import torch
import torch.nn as nn


class Brain(nn.Module):
    def __init__(self, in_size: int, H: int):
        super().__init__()
        self.H = H
        self.layers = nn.Sequential(
            nn.Linear(in_size, 256),   # row 1: 256 judges
            nn.ReLU(),
            nn.Linear(256, 256),       # row 2: 256 judges
            nn.ReLU(),
            nn.Linear(256, H*14),       # row 3: one judge per plan number, no ReLU
        )

    def forward(self, x):
        B = x.shape[0]
        flat = self.layers(x)               # [B, H*14]
        return flat.reshape(B, self.H ,14)     # [B, H, 14]


if __name__ == "__main__":
    brain = Brain(78, 32)
    x = torch.randn(2, 78)
    plan = brain(x)
    assert plan.shape == (2, 32, 14)
    print("ok", plan.shape)