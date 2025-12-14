import torch
import numpy as np
from mlmd.runs.langerin.langerin_dataset import LangerinDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv
from torch_geometric.transforms import ToSparseTensor
from torch_geometric.nn import GCN
from argparse import ArgumentParser
import os

parser = ArgumentParser()
parser.add_argument("--root-path", type=str, required=True, help="Directory containing data files.")
parser.add_argument("--edge-path", type=str, required=True, help="Path to molecular edges.")
parser.add_argument("--lr",        type=float, required=True, help="Model learning rate.")
parser.add_argument("--epochs",    type=int, required=True, help="Number of training epochs.")
args = parser.parse_args()

ROOT_PATH = args.root_path
EDGE_PATH = args.edge_path
LR        = args.lr
EPOCHS    = args.epochs

# Define 75/25 dataset split based on temperature
temps       = np.arange(300, 500 + 1)
train_temps = [t for t in temps if not(t % 4 == 0)]  # roughly 75%
val_temps   = [t for t in temps if t % 4 == 0]       # roughly 25%

print(len(train_temps))
print(len(val_temps))

train_set = LangerinDataset(ROOT_PATH)
val_set   = LangerinDataset(ROOT_PATH)

train_set.paths = [p for p in train_set.paths if int(float(os.path.basename(p).split('_')[0].rstrip("K"))) in train_temps]
val_set.paths   = [p for p in val_set.paths   if int(float(os.path.basename(p).split('_')[0].rstrip("K"))) in val_temps]

train_loader = DataLoader(train_set, batch_size=32)
val_loader = DataLoader(val_set, batch_size=32)

# Load fixed molecule edges
edge_index = torch.load(EDGE_PATH)
edges = edge_index.coalesce().indices()

# Define model
model = GCN(in_channels=6,
            hidden_channels=32,
            out_channels=3,
            num_layers=3,
            act="relu")

model = torch.compile(model)

# Define optimizer and loss
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = torch.nn.MSELoss(reduction="mean")

# Training loop
model.train()
for epoch in range(EPOCHS):
    for batch in train_loader:
        optimizer.zero_grad()
        
        out = model(batch["x"], edges)
        print(out.shape)
        loss = loss_fn(out, batch["y"])

        loss.backward()
        optimizer.step()