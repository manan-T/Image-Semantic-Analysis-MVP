import torch

m = torch.jit.load("exports/model.ts", map_location="cpu").eval()
x = torch.randn(1, 3, 384, 384)
with torch.no_grad():
    y = m(x)
print("TorchScript ok | in:", tuple(x.shape), "out:", tuple(y.shape))
