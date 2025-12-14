import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import nanometer
import pdbfixer
import numpy as np
import torch

from pathlib import Path
from argparse import ArgumentParser

import matplotlib.pyplot as plt

parent = Path(__file__).parent.parent.parent
file = parent / "pdb" / "3P5G_processed.pdb"
molecule = PDBFile(str(file))
N = molecule.topology.getNumAtoms()

p1 = []
p2 = []
v  = []
for bond in molecule.topology.bonds():

    # add edge in both directions for undirected
    p1.append(bond[0].index)
    p2.append(bond[1].index)

    p1.append(bond[1].index)
    p2.append(bond[0].index)

    # add weight of 1
    v.append(1)
    v.append(1)

i = torch.tensor([p1, p2])
v = torch.tensor(v, dtype=torch.float32)
rep = torch.sparse_coo_tensor(i, v, size=(N, N))

torch.save(rep, "3P5G_COO.pt")

dense = rep.to_dense()
fig, ax = plt.subplots()
fig.dpi = 300
ax.imshow(dense.cpu().numpy(), cmap="viridis")
plt.savefig("bond_map.png")
