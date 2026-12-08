"""The topology index behind get_neighbors must not outlive the topology it indexes.

get_neighbors used to walk `self.topology` on every call, so it could not be wrong
about which topology it was answering for. This package answers from an index built
once and kept, which is the whole speed-up -- and the one way that could go wrong is
the index surviving a change to the structure it describes.

test_equivalence.py never gets near this: it builds a Structure, asks, and throws it
away. These tests do what it cannot, and swap the topology underneath a live
Structure.
"""

import pathlib
import warnings

warnings.filterwarnings("ignore")

import pytest  # noqa: E402
from openmm.app import PDBFile  # noqa: E402

import interfacea as ia  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent / "data"

RADIUS = 5.0


def structure(name):
    pdb = PDBFile(str(DATA / (name + ".pdb")))
    pdb.topology.createDisulfideBonds(pdb.positions)
    return ia.Structure("frame.pdb", pdb)


@pytest.mark.parametrize("first_name,second_name", [
    ("1ycr_prepped", "2nla_prepped"),   # swapping in a bigger topology
    ("2nla_prepped", "1ycr_prepped"),   # and a smaller one, where indices go stale
    # The hard one: a different topology with exactly the same atom, residue and
    # chain counts. Counting cannot tell these apart, so only checking that it is
    # still the same topology object catches the swap.
    ("1ycr_prepped", "1ycr_prepped"),
])
def test_index_follows_a_replaced_topology(first_name, second_name):
    mol = structure(first_name)
    other = structure(second_name)

    probe = list(mol.topology.atoms())[100]
    before = mol.get_neighbors(probe, radius=RADIUS, level="atom")
    assert before, "the probe should have neighbours to begin with"

    mol.topology = other.topology
    after = mol.get_neighbors(probe, radius=RADIUS, level="atom")

    new_atoms = set(other.topology.atoms())
    assert after, "the replaced topology should still answer"
    assert all(atom in new_atoms for atom in after), (
        "get_neighbors returned atoms from the topology that was replaced -- the "
        "cached index did not notice the swap"
    )


def test_stale_indices_are_skipped_not_raised():
    """A smaller topology leaves the k-d tree holding indices nothing answers to.

    The original filtered the topology by membership, so an index it did not know
    simply never matched and no one heard about it. The index-based version has to
    behave the same way rather than raising a KeyError.
    """
    mol = structure("2nla_prepped")
    small = structure("1ycr_prepped")

    probe = list(mol.topology.atoms())[-1]
    mol.topology = small.topology

    for level in ("atom", "residue", "chain"):
        mol.get_neighbors(probe, radius=20.0, level=level)  # must not raise


@pytest.mark.parametrize("level", ["atom", "residue", "chain"])
def test_results_come_in_topology_order(level):
    """Order is part of the answer, and it is the topology's own order."""
    mol = structure("1ycr_prepped")
    chain = list(mol.topology.chains())[0]

    found = mol.get_neighbors(chain, radius=8.0, level=level)
    if level == "atom":
        order = {a: i for i, a in enumerate(mol.topology.atoms())}
    elif level == "residue":
        order = {r: i for i, r in enumerate(mol.topology.residues())}
    else:
        order = {c: i for i, c in enumerate(mol.topology.chains())}

    positions = [order[item] for item in found]
    assert positions == sorted(positions), "results are not in topology order"
