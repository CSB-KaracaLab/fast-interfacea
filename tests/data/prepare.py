"""Rebuild a bundled test structure from its RCSB entry.

The `*_prepped.pdb` files beside this script are protein-only, hydrogen-complete
structures -- the shape DynaPIN hands interfacea, frame by frame. They are committed
rather than built on the fly so that the reference dumps mean something: PDBFixer's
output depends on its version, and a structure that changed underfoot would turn
every equivalence failure into a guessing game.

Run this only to add a new structure, or to move to a newer PDBFixer on purpose.

Usage:  python prepare.py 1ycr 1ycr_prepped.pdb
"""

import sys
import urllib.request

from openmm.app import PDBFile
from pdbfixer import PDBFixer


def prepare(pdb_id, out_path):
    url = "https://files.rcsb.org/download/%s.pdb" % pdb_id.upper()
    with urllib.request.urlopen(url) as response:
        raw = response.read().decode()

    fixer = PDBFixer(pdbfile=__import__("io").StringIO(raw))
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    fixer.missingResidues = {}          # keep the crystal's own chain breaks
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)

    with open(out_path, "w") as handle:
        PDBFile.writeFile(fixer.topology, fixer.positions, handle)

    print("%s: %d residues, %d atoms, chains %s"
          % (out_path,
             fixer.topology.getNumResidues(),
             fixer.topology.getNumAtoms(),
             [c.id for c in fixer.topology.chains()]))


if __name__ == "__main__":
    prepare(sys.argv[1], sys.argv[2])
