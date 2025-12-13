import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import nanometer
import pdbfixer

from pathlib import Path
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("--step-size",  required=True, type=float, help="Number of femtoseconds per step.")
parser.add_argument("--integrator", required=True, type=str, help="Which integrator to use (verlet or langevin)")
parser.add_argument("--initial-xml", required=True, type=str, help="Which initial state file to use.")
args = parser.parse_args()

# -----
# Paths
# -----
data_path = Path(__file__).parent.parent.parent
file = data_path / "pdb" / "3P5G_processed.pdb"
molecule = PDBFile(str(file))

force_field = ForceField("amber14/protein.ff14SB.xml",
                         "amber14/tip3p.xml",
                         "implicit/gbn2.xml")

# ---------------------
# Production parameters
# ---------------------
TIME      = 10  # ns
STEP_SIZE = args.step_size   # fs
STEPS     = int(int(1e6) * TIME / STEP_SIZE)

LOG_REPORT_INTERVAL = STEPS // 100   # want 100 saves
DCD_REPORT_INTERVAL = STEPS // 1000  # want 1000 saves

if args.integrator == "verlet":
    log_path = f"{STEP_SIZE}fs_verlet_simulation.log"
    dcd_path = f"{STEP_SIZE}fs_verlet_trajectory.dcd"
elif args.integrator == "langevin":
    log_path = f"{STEP_SIZE}fs_langevin_simulation.log"
    dcd_path = f"{STEP_SIZE}fs_langevin_trajectory.dcd"
else:
    raise RuntimeError("Integrator not supported (choose verlet or langevin).")

print(f"Running {STEPS} steps with {STEP_SIZE} fs per step")
print(f"Log interval:", LOG_REPORT_INTERVAL)
print(f"DCD interval:", DCD_REPORT_INTERVAL)

# ---------------------------------
# Prepare system for NVE production
# ---------------------------------

# Define system
system = force_field.createSystem(
    molecule.topology,
    nonbondedMethod=mm.app.NoCutoff,  # calculate all interactions, no cutoff
    constraints=mm.app.HBonds         # disable H-bond vibration (eliminate need to resolve high frequency H-bond vibrations)
)   

# Define integrator
if args.integrator == "verlet":
    integrator = mm.VerletIntegrator(STEP_SIZE * unit.femtoseconds)
elif args.integrator == "langevin":
    integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 1.0*unit.femtoseconds)  # heat bath temp, friction coeff, step size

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

simulation.loadState(args.initial_xml)
simulation.reporters = []
simulation.reporters.append(
    mm.app.StateDataReporter(
        log_path,
        LOG_REPORT_INTERVAL,
        step=True,
        potentialEnergy=True,
        totalEnergy=True,
        temperature=True,
        progress=True,
        remainingTime=True,
        speed=True,
        totalSteps=STEPS,
        separator='\t')
)

simulation.reporters.append(
    mm.app.DCDReporter(dcd_path, DCD_REPORT_INTERVAL)
)

# --------------
# Run simulation
# --------------
print("Running production...")
simulation.step(STEPS)