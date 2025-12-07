import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import nanometer
import pdbfixer

from pathlib import Path

data_path = Path(__file__).parent.parent
file = data_path / "pdb" / "3P5G_processed.pdb"
molecule = PDBFile(str(file))

force_field = ForceField("amber14/protein.ff14SB.xml",
                         "amber14/tip3p.xml",
                         "implicit/gbn2.xml")

# Create system
system = force_field.createSystem(
    molecule.topology,
    nonbondedMethod=mm.app.NoCutoff,  # calculate all interactions, no cutoff
    constraints=mm.app.HBonds         # disable H-bond vibration for larger timesteps (no need to resolve vibrations)
)

system.addForce(
    mm.AndersenThermostat(300*unit.kelvin, 1/unit.picosecond)
)

integrator = mm.VerletIntegrator(2.0*unit.femtoseconds)
integrator.setConstraintTolerance(0.00001)

simulation = mm.app.Simulation(
    molecule.topology,
    system,
    integrator,
    mm.Platform.getPlatformByName('CPU')
)

simulation.context.setPositions(molecule.positions)

# Minimize energy
simulation.minimizeEnergy()

state = simulation.context.getState(getPositions=True)
molecule.positions = state.getPositions()