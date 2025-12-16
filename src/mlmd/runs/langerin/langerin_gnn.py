import torch
import torch.nn.functional as F
import numpy as np
from mlmd.runs.langerin.langerin_dataset import LangerinDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv
from torch_geometric.transforms import ToSparseTensor
from torch_geometric.nn import GCN
from argparse import ArgumentParser
from tqdm import tqdm
from pathlib import Path
import os

torch.set_float32_matmul_precision('high')
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)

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
DEVICE    = "cuda:0"

parent = Path(__file__).parent.parent.parent
OUTPUT_PATH = parent / "outputs" / f"{os.path.basename(ROOT_PATH)}_GNN"
OUTPUT_PATH.mkdir(parents=False, exist_ok=True)

# Define 75/25 dataset split based on temperature
temps       = np.arange(300, 500 + 1)
train_temps = [int(t) for t in temps if not(t % 8 == 0)]  # roughly 75%
val_temps   = [int(t) for t in temps if t % 8 == 0]       # roughly 25%

train_set = LangerinDataset(ROOT_PATH)
val_set   = LangerinDataset(ROOT_PATH)

train_set.paths = [p for p in train_set.paths if int(float(os.path.basename(p).split('_')[0].rstrip("K"))) in train_temps]
val_set.paths   = [p for p in val_set.paths   if int(float(os.path.basename(p).split('_')[0].rstrip("K"))) in val_temps]

train_loader = DataLoader(train_set, batch_size=16)
val_loader = DataLoader(val_set, batch_size=16)

# Load fixed molecule edges
edge_index = torch.load(EDGE_PATH)
edges = edge_index.coalesce().indices().to(DEVICE)

# Define model
model = GCN(in_channels=6,
            hidden_channels=64,
            out_channels=3,
            num_layers=5,
            act="relu").to(DEVICE)

# Define optimizer and loss
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = torch.nn.MSELoss(reduction="mean")

# Define logger
logger = dict(train_epoch_loss      = [],
              train_epoch_loss_vals = [],
              val_epoch_loss        = [],
              val_epoch_loss_vals   = [],
              error_after           = [],
              error_before          = [],
              temperatures          = [])

# Train model
for epoch in range(EPOCHS):

    # Train loop
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    train_epoch_loss = 0

    for i, batch in enumerate(pbar):
        optimizer.zero_grad()
        
        out = model(batch["x"].to(DEVICE), edges)
        loss = loss_fn(out, batch["y"].to(DEVICE))

        loss.backward()
        optimizer.step()

        train_epoch_loss += loss.item()
        pbar.set_description(f"Train loss: {train_epoch_loss / (i+1)}")
        logger["train_epoch_loss_vals"].append(loss.detach().cpu())

    logger["train_epoch_loss"].append(train_epoch_loss / len(train_loader))

    # Validation loop
    model.eval()
    pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    val_epoch_loss = 0
    for i, batch in enumerate(pbar):
        out = model(batch["x"].to(DEVICE), edges)
        loss = loss_fn(out, batch["y"].to(DEVICE))
        val_epoch_loss += loss.item()
        pbar.set_description(f"Validation loss: {val_epoch_loss / (i+1)}")
        logger["val_epoch_loss_vals"].append(loss.detach().cpu())

    logger["val_epoch_loss"].append(val_epoch_loss / len(val_loader))

    print()


# Evaluate the GNN's corrective ability
model.eval()
with torch.no_grad():
    for i, sample in enumerate(val_set):
        G_start_end = sample["x"].unsqueeze(0).to(DEVICE)  # contains the start structure, and the end structure after a single time step
        G_end = sample["x"][:, 3:].unsqueeze(0).to(DEVICE) # contains just the end structure
        
        # in principle this back-calculation is correct, but ideally we would have directly saved the reference to avoid numerical error
        ref = G_end - sample["y"].unsqueeze(0).to(DEVICE)  # contains reference structure aligned with the above end time point

        # predict the error incurred and compute the corrected structure
        pred_error = model(G_start_end, edges)
        G_corrected = G_end - pred_error

        # calculate the extent to which the corrected structure matches the reference structure
        error_before_correction = F.mse_loss(G_end, ref, reduction="mean")
        error_after_correction  = F.mse_loss(G_corrected, ref, reduction="mean")

        logger["error_before"].append(error_before_correction.item())
        logger["error_after"].append(error_after_correction.item())
        logger["temperatures"].append(sample["temp"])


# Save everything
torch.save(logger, OUTPUT_PATH / "logger.pt")
torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    },
    OUTPUT_PATH / f"model_{EPOCHS}epochs.pt")

