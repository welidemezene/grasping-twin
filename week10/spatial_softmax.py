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
    
    
    def forward(self, features):
        B, C, H, W = features.shape

        flat = features.reshape(B,C,H*W)

        votes = torch.softmax(flat, dim=-1)

        x = (votes * self.pos_x).sum(dim=-1)

        y = (votes * self.pos_y).sum(dim=-1)

        points = torch.stack([x,y], dim=-1)
        return points.reshape(B, C * 2)



if __name__ == "__main__":
    finder = SpatialSoftmax(3, 3)
    picture = torch.zeros(1, 1, 3, 3)
    picture[0, 0, 0, 2] = 10.0
    print(finder(picture))

    picture = torch.zeros(1,1,3,3)
    print(finder(picture))
    picture = torch.zeros(2,4,3,3)
    print(finder(picture))
    print(finder(picture).shape)



























    