import torch
from torch_geometric.nn import GCN, summary

model = GCN(in_channels=6, hidden_channels=64, out_channels=3, num_layers=5)
x = torch.randn(2133, 6)
edges = torch.randint(100, size=(2, 4348))

print(summary(model, x, edges))
