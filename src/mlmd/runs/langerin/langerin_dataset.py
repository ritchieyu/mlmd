import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import nanometer
import torch
import numpy as np
import xml.etree.ElementTree as ET

from pathlib import Path
from argparse import ArgumentParser
from tqdm import tqdm
from torch_geometric.data import Dataset
import os

class LangerinDataset(Dataset):
    def __init__(self, root, transform=None):
        super().__init__(transform=transform)
        self.paths = sorted([os.path.join(root, p) for p in os.listdir(root)])

    def len(self):
        return len(self.paths)
    
    def get(self, idx):
        path = self.paths[idx]
        data = torch.load(path)
        temp = int(float(os.path.basename(path).split("_")[0].rstrip("K")))
        data["temp"] = temp
        return data


if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument("--reference-dir", required=True, type=str, help="Directory containing the reference xml files.")
    parser.add_argument("--data-dir", required=True, type=str, help="Directory containing the data files, computed at equal/larger time steps.")
    args = parser.parse_args()

    parent = Path(__file__).parent.parent.parent
    ref_dir = Path(args.reference_dir)
    data_dir = Path(args.data_dir)

    STEP_SIZE = int(float(str(data_dir.name).rstrip("fs")))
    output_dir = parent / "outputs" / f"{STEP_SIZE}fs_data"
    output_dir.mkdir(parents=False, exist_ok=True)

    # match time steps
    matches = dict()
    for p in data_dir.iterdir():
        TEMPERATURE = float(str(p.name).split('_')[0].rstrip('K'))
        END_STEP    = int(str(p.name).split('_')[1].lstrip('step'))  # end time step

        matches[(TEMPERATURE, END_STEP)] = (ref_dir / f"{TEMPERATURE}K_step{END_STEP}_1.0fs.xml",              # end state after several steps of reference simulation
                                            ref_dir / f"{TEMPERATURE}K_step{END_STEP - STEP_SIZE}_1.0fs.xml",  # start state of reference simulation
                                            p)                                                                 # end state after large time step

    # compute and save difference .xml files
    for k, v in tqdm(matches.items()):

        tensors = []
        
        for p in v:
            tree = ET.parse(p)
            root = tree.getroot()

            positions = []
            for pos in root.find("Positions"):
                positions.append([
                    float(pos.attrib["x"]),
                    float(pos.attrib["y"]),
                    float(pos.attrib["z"]),
                ])

            positions = torch.tensor(positions, dtype=torch.float)
            tensors.append(positions)

        x = torch.cat((tensors[1], tensors[2]), dim=1)  # GNN input
        y = tensors[2] - tensors[0]                     # GNN label

        torch.save(dict(x=x, y=y), output_dir / f"{k[0]}K_step{k[1]}_{float(STEP_SIZE)}fs.pt")
