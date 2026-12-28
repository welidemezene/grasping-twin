import torch
import torch.nn as nn
from spatial_softmax import SpatialSoftmax

B, K = 2, 32

fake = torch.randn(B, 512, 15, 20)
knobs = nn.Conv2d(512, K, kernel_size=1)
finder = SpatialSoftmax(15, 20)

maps = knobs(fake)
assert maps.shape == (B, K, 15, 20)

points = finder(maps)
assert points.shape == (B, K * 2)

print("ok", maps.shape, points.shape)
