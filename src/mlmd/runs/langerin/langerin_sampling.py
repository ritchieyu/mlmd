import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import nanometer
import pdbfixer
import numpy as np

from pathlib import Path
from argparse import ArgumentParser
from tqdm import tqdm

parser = ArgumentParser()
parser.add_argument("--step-size",  required=True, type=float, help="Number of femtoseconds per step.")
args = parser.parse_args()

## TODO: generalize this calculation
#MAX_TEMP_INDEX = 199
#MAX_TIME_STEP = 128
#MAX_INDEX = MAX_TEMP_INDEX - MAX_TIME_STEP

# NOTE: This is done to conserve computation for the purposes of the report
MAX_INDEX = 20

STEP_SIZE = args.step_size

# -----
# Paths
# -----
parent = Path(__file__).parent.parent.parent
file = parent / "pdb" / "3P5G_processed.pdb"
molecule = PDBFile(str(file))

data_path = parent / "outputs" / "ground_truth_annealing" / "data"
out_path = parent / "outputs" / f"{STEP_SIZE}fs"
out_path.mkdir(parents=False, exist_ok=True)

force_field = ForceField("amber14/protein.ff14SB.xml",
                         "amber14/tip3p.xml",
                         "implicit/gbn2.xml")

for p in tqdm(data_path.iterdir()):

    INITIAL_XML = str(p)
    TEMPERATURE = float(str(p.name).split('_')[0].rstrip('K'))
    START_STEP  = int(str(p.name).split('_')[1].lstrip('step'))

    if START_STEP > MAX_INDEX:
        continue

    SAVE_XML    = out_path / f"{TEMPERATURE}K_step{int(START_STEP + STEP_SIZE)}_{STEP_SIZE}fs.xml"

    # Define system
    system = force_field.createSystem(
        molecule.topology,
        nonbondedMethod=mm.app.NoCutoff,  # calculate all interactions, no cutoff
        constraints=mm.app.HBonds         # disable H-bond vibration (eliminate need to resolve high frequency H-bond vibrations)
    )   

    # Define integrator
    integrator = mm.LangevinMiddleIntegrator(TEMPERATURE*unit.kelvin, 1/unit.picosecond, STEP_SIZE*unit.femtoseconds)  # heat bath temp, friction coeff, step size
    integrator.setConstraintTolerance(1e-6)

    # Define platform
    platform = mm.Platform.getPlatformByName('CUDA')
    platform.setPropertyDefaultValue("Precision", "mixed")
    print("Precision:", platform.getPropertyDefaultValue("Precision"))

    # Define simulation
    simulation = mm.app.Simulation(
        molecule.topology,
        system,
        integrator,
        platform
    )

    simulation.loadState(INITIAL_XML)
    simulation.step(1)
    simulation.saveState(str(out_path / SAVE_XML))
