import openmm as mm
from openmm import *
from openmm.app import *
import sys
import json

from pathlib import Path

# ------------------
# Load configuration
# ------------------
config_path = sys.argv[1]
with open(config_path, "r") as f:
    config = json.load(f)

PDB = config["pdb"]
TEMPERATURE = config["temperature"]

LOG_PATH   = f"{TEMPERATURE}_langerin_EQ.log"
DCD_PATH   = f"{TEMPERATURE}_langerin_EQ.dcd"
STATE_PATH = f"{TEMPERATURE}_langerin_EQ.xml"

# --------------------------------------------------
# Load molecule and force field (implicit solvation)
# --------------------------------------------------
molecule = PDBFile(PDB)
force_field = ForceField("amber14/protein.ff14SB.xml",
                         "amber14/tip3p.xml",
                         "implicit/gbn2.xml")

# --------------------
# Equilibration in NVT
# --------------------

# Define system
system = force_field.createSystem(
    molecule.topology,
    nonbondedMethod=mm.app.NoCutoff,  # calculate all interactions, no cutoff
    constraints=mm.app.HBonds         # disable H-bond vibration for larger timesteps (no need to resolve vibrations)
)

# Define integrator
integrator = mm.LangevinMiddleIntegrator(TEMPERATURE*unit.kelvin, 1/unit.picosecond, 0.125*unit.femtoseconds)  # heat bath temp, friction coeff, step size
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

simulation.context.setPositions(molecule.positions)

# Minimize energy
print("Minimizing energy...")

simulation.minimizeEnergy()
state = simulation.context.getState(getPositions=True)
molecule.positions = state.getPositions()

# NVT equilibration
print("Running NVT equilibration...")

steps = 1200000  # 1200000 * (1/8) fs = 150 ps
simulation.reporters.append(
    mm.app.StateDataReporter(
        LOG_PATH,
        1000,
        step=True,
        potentialEnergy=True,
        totalEnergy=True,
        temperature=True,
        progress=True,
        remainingTime=True,
        speed=True,
        totalSteps=steps,
        separator='\t')
)

simulation.reporters.append(
    mm.app.DCDReporter(DCD_PATH, 200)
)

simulation.step(steps)
simulation.saveState(STATE_PATH)