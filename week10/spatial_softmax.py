import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialSoftmax(nn.Module):
    def __init__(self, height: int, width: int):
        super().__init__()
        # 1. Create 1D rulers from -1 to +1 along width (x) and height (y)
        xs = torch.linspace(-1.0, 1.0, width)   # e.g., [-1, 0, +1] for width=3
        ys = torch.linspace(-1.0, 1.0, height)  # e.g., [-1, 0, +1] for height=3

        # 2. Expand into 2D grids matching [height, width]
        # indexing="ij" makes grid_y vary along rows (height) and grid_x vary along columns (width)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        # 3. Flatten to 1D lists of length H*W and register as buffers (moves to GPU automatically, not trained)
        self.register_buffer("pos_x", grid_x.reshape(-1))  # shape: [H * W]
        self.register_buffer("pos_y", grid_y.reshape(-1))  # shape: [H * W]
