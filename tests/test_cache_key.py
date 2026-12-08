"""The cache is only safe if its key names everything the matcher reads.

test_equivalence.py checks that whole structures come out right, which is the claim
that matters -- but it cannot reach a key that is too coarse in a way the twenty
standard amino acids never expose. A key that forgot the group's bonds, or a residue's
bond multiplicity, would sail through it and then hand one caller another caller's
answer the first time somebody defined a group of their own.

These tests go at that directly: build two things that differ *only* in the part of
the key under test, ask the same question of both, and insist on two answers.
"""

import pathlib
import warnings

warnings.filterwarnings("ignore")

import pytest  # noqa: E402
from openmm.app import PDBFile  # noqa: E402

import interfacea as ia  # noqa: E402
from interfacea.functional_groups import FunctionalGroup, clear_match_cache  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent / "data"

CARBON, OXYGEN = 6, 8


@pytest.fixture(scope="module")
def aspartate():
    """One ASP residue, with the carboxylate the tests below aim at."""
    pdb = PDBFile(str(DATA / "1ycr_prepped.pdb"))
    pdb.topology.createDisulfideBonds(pdb.positions)
    mol = ia.Structure("frame.pdb", pdb)
    for residue in mol.topology.residues():
        if residue.name == "ASP":
            return residue
    pytest.skip("no ASP in the test structure")


def test_bonds_are_part_of_the_group_key(aspartate):
    """Same atoms, different wiring: a fork and a chain are not the same group."""
    clear_match_cache()

    #    O          and        C -- O -- O
    #   /
    # -- C -- O
    fork = FunctionalGroup(name="fork", charge=0,
                           elements=[CARBON, OXYGEN, OXYGEN], bonds=[(0, 1), (0, 2)])
    chain = FunctionalGroup(name="chain", charge=0,
                            elements=[CARBON, OXYGEN, OXYGEN], bonds=[(0, 1), (1, 2)])

    assert fork.match(aspartate), "the carboxylate should match the fork"
    # Asked second, and sharing every element with the fork. An oxygen-oxygen bond
    # does not exist in aspartate, so this must come back empty.
    assert chain.match(aspartate) == [], (
        "the chain matched where only the fork should -- the cache key is not "
        "distinguishing two groups by their bonds"
    )


def test_max_bonds_is_part_of_the_group_key(aspartate):
    """Same shape, different bond allowance: one matches, the other must not."""
    clear_match_cache()

    permissive = FunctionalGroup(name="permissive", charge=0,
                                 elements=[CARBON, OXYGEN], bonds=[(0, 1)],
                                 max_bonds=[99, 99])
    # A carboxylate oxygen carries at least one bond, so allowing none rejects it.
    strict = FunctionalGroup(name="strict", charge=0,
                             elements=[CARBON, OXYGEN], bonds=[(0, 1)],
                             max_bonds=[99, 0])

    assert permissive.match(aspartate), "carbon bonded to oxygen should match"
    assert strict.match(aspartate) == [], (
        "the strict group reused the permissive group's answer -- max_bonds is not "
        "in the cache key"
    )


def test_residue_bond_multiplicity_is_part_of_the_key(aspartate):
    """A bond recorded twice is invisible in the graph but visible to max_bonds.

    `residue._g` is a set of edges and collapses a duplicate; `bonds_per_atom` is a
    list and keeps it. So two residues can share a graph and still answer differently,
    and the key has to carry the counts as well as the graph.
    """
    clear_match_cache()

    # Only oxygens with a single bond can match this group.
    group = FunctionalGroup(name="single-bonded oxygen", charge=0,
                            elements=[CARBON, OXYGEN], bonds=[(0, 1)],
                            max_bonds=[99, 1])
    before = len(group.match(aspartate))
    assert before, "every carboxylate oxygen has exactly one bond"

    # Record one such oxygen's bond a second time. `_g` does not change -- it is a set
    # of edges -- so a key built from the graph alone would not notice. The count does
    # change, from 1 to 2, which puts the oxygen over its allowance.
    oxygen = next(a for a in aspartate.atoms()
                  if a.element.atomic_number == OXYGEN
                  and len(aspartate.bonds_per_atom.get(a, [])) == 1)
    partner = aspartate.bonds_per_atom[oxygen][0]
    aspartate.bonds_per_atom[oxygen].append(partner)
    try:
        after = len(group.match(aspartate))
        assert after < before, (
            "doubling an oxygen's bond changed nothing -- the residue's bond counts "
            "are not in the cache key, so the stale answer came back"
        )
    finally:
        aspartate.bonds_per_atom[oxygen].remove(partner)
        clear_match_cache()


def test_caller_cannot_poison_the_cache(aspartate):
    """What `match` hands back is the caller's to keep, not the cache's copy."""
    clear_match_cache()

    group = FunctionalGroup(name="carboxylate", charge=0,
                            elements=[CARBON, OXYGEN, OXYGEN], bonds=[(0, 1), (0, 2)])

    first = group.match(aspartate)
    assert first
    first[0].append(first[0][0])        # a caller mangling what it was given
    first.append(["nonsense"])

    second = group.match(aspartate)
    assert len(second) == len(first) - 1
    assert all(len(g) == 3 for g in second), "the cache handed out a mangled match"


def test_clearing_the_cache_changes_nothing_but_speed(aspartate):
    group = FunctionalGroup(name="carboxylate", charge=0,
                            elements=[CARBON, OXYGEN, OXYGEN], bonds=[(0, 1), (0, 2)])

    clear_match_cache()
    cold = [[a.name for a in g] for g in group.match(aspartate)]
    warm = [[a.name for a in g] for g in group.match(aspartate)]
    clear_match_cache()
    cold_again = [[a.name for a in g] for g in group.match(aspartate)]

    assert cold == warm == cold_again
