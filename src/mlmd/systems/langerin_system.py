import openmm as mm
from openmm import *
from openmm.app import *
from openmm.unit import nanometer
import pdbfixer

from pathlib import Path

data_path = Path(__file__).parent.parent

file           = data_path / "pdb" / "3P5G.pdb"
chain_file     = data_path / "pdb" / "3P5G_chainA.pdb"
fixed_file     = data_path / "pdb" / "3P5G_chainA_fixed.pdb"
numbered_file  = data_path / "pdb" / "3P5G_chainA_fixed_numbered.pdb"
processed_file = data_path / "pdb" / "3P5G_processed.pdb"

# Check for alternative atom positions in Chain A
with open(file) as pdb_file:
    for line in pdb_file:
        if not line.startswith("ATOM"):
            continue
        if not line[21] == "A":
            continue
        if line[16] != " ":
            print(line.strip())

# Keeps residues 198 to 325 and the calcium atom
allowed_res_ids = list(range(198, 326)) + [500]

# # Keeps residues 198 to 325
# allowed_res_ids = list(range(198, 326))

# Copy desired information from one file to another
with open(file) as in_file:
    with open(str(chain_file), "w") as out_file:
        for line in in_file:
            if line.startswith(("ATOM", "TER", "HETATM")):

                # We only want to keep Chain A
                if not line[21] == "A":
                    continue

                # Determine if residue ID is allowed
                if not int(line[22:26]) in allowed_res_ids:
                    continue

                # Check for alternative atoms and only keep location A
                if line[16] == "B":
                    continue
                if line[16] == "A":
                    line = line[:16] + " " + line[17:]

            out_file.write(line)

# ------------------------------
# Add missing residues and atoms
# ------------------------------
fixer = pdbfixer.PDBFixer(str(chain_file))
fixer.findMissingResidues()
fixer.findMissingAtoms()
print(fixer.missingResidues)

fixer.addMissingAtoms()  # Apply the fix
mm.app.PDBFile.writeFile(fixer.topology, fixer.positions, open(str(fixed_file), 'w'))

# ---------------------
# Fix residue numbering
# ---------------------
offset = 192  # Residue numbering should start here

# Fix residue numbering
with open(fixed_file) as in_file:
    with open(numbered_file, "w") as out_file:
        for line in in_file:
            if line.startswith(("ATOM", "TER", "HETATM")) and line[21] == "A":
                resid = int(line[22:26]) + offset
                line = line[:22] + f"{resid:>4}" + line[26:]
            out_file.write(line)


# Implicit solvation
force_field = ForceField("amber14/protein.ff14SB.xml",
                         "amber14/tip3p.xml",
                         "implicit/gbn2.xml")

molecule = PDBFile(str(numbered_file))
model = mm.app.Modeller(molecule.topology, molecule.positions)
model.addHydrogens(force_field)

molecule.positions = model.getPositions()
molecule.topology = model.getTopology()

with open(str(processed_file), "w") as out_file:
    molecule.writeFile(
        molecule.topology, molecule.positions,
        file=out_file
    )

# Confirm the system is dry
residues = [r.name for r in molecule.topology.residues()]
assert residues.count("HOH") == 0, "Water molecule detected"