import torch
# address = torch.tensor([-1.0, 0.0, 1.0])
# score = torch.tensor([5.0,1.0 , 1.0])

# votes = torch.softmax(score, dim=0)
# x = (votes * address).sum()

# print(votes)
# print(x)

picture = torch.tensor([
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 10.0, 0.0],
])

pos_x = torch.tensor([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0])
pos_y = torch.tensor([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

flat = picture.reshape(-1)
votes = torch.softmax(flat, dim=0)

x = (votes * pos_x).sum()
y = (votes * pos_y).sum()
print("x:", x, "y:", y)