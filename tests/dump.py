"""Write down everything an interfacea build could possibly disagree about.

The point of this file is to be run twice -- once against upstream interfacea and
once against this package -- so that the two dumps can be compared. It therefore
touches every code path the optimisation rewrites:

  * ``Structure.get_neighbors`` at all three levels, over a deterministic spread of
    atoms, residues and chains, and at three radii. The patched version answers from
    a cached index instead of walking the topology, so an index that went stale or
    lost its ordering would show up here.
  * the three analyses DynaPIN runs, with their default arguments.
  * the same three with ``include_intra=True``, which brings in far more functional
    group matches, and so exercises the match cache much harder.
  * the same three with loosened cut-offs, so that the geometry filters admit pairs
    the defaults reject.

Every table is sorted before it is written, so that a difference in the dump is a
difference in content rather than in the order pandas happened to append rows.

Usage:  python dump.py <structure.pdb> <output.txt>
"""

import sys
import warnings

warnings.filterwarnings("ignore")

from openmm.app import PDBFile  # noqa: E402

import interfacea as ia  # noqa: E402


# The three analyses, under three sets of arguments. "dynapin" is what DynaPIN itself
# calls; the other two widen the search so that more of the library is covered.
RUNS = (
    ("dynapin", [("get_hbonds", dict(strict=True)),
                 ("get_hydrophobic", {}),
                 ("get_ionic", {})]),
    ("intra",   [("get_hbonds", dict(strict=True, include_intra=True)),
                 ("get_hydrophobic", dict(include_intra=True)),
                 ("get_ionic", dict(include_intra=True))]),
    ("loose",   [("get_hbonds", dict(strict=False, max_distance=3.2, min_angle=100.0)),
                 ("get_hydrophobic", dict(max_distance=5.5)),
                 ("get_ionic", dict(max_distance=6.0))]),
)

NEIGHBOUR_RADII = (3.0, 5.0, 8.0)


def load(pdb_path):
    """Read a structure the way DynaPIN feeds frames to interfacea."""
    pdb = PDBFile(pdb_path)
    pdb.topology.createDisulfideBonds(pdb.positions)
    return ia.Structure("frame.pdb", pdb)


def sample(items, count):
    """Pick `count` entities, evenly spread, so the choice does not depend on luck."""
    if not items:
        return []
    step = max(1, len(items) // count)
    return [(items[i], i) for i in range(0, len(items), step)]


def write_neighbours(mol, out):
    atoms = list(mol.topology.atoms())
    residues = list(mol.topology.residues())
    chains = list(mol.topology.chains())

    probes = ([(e, "atom%d" % i) for e, i in sample(atoms, 40)]
              + [(e, "res%d" % i) for e, i in sample(residues, 20)]
              + [(c, "chain%d" % i) for i, c in enumerate(chains)])

    for level in ("atom", "residue", "chain"):
        for entity, tag in probes:
            for radius in NEIGHBOUR_RADII:
                found = mol.get_neighbors(entity, radius=radius, level=level)
                # Identity and order both matter, so print what came back as it came.
                ids = [str(getattr(o, "index", None) if hasattr(o, "index") else o.id)
                       for o in found]
                out.write("NEIGH %s %s r=%s n=%d %s\n"
                          % (level, tag, radius, len(ids), ",".join(ids)))


def write_tables(pdb_path, out):
    for tag, calls in RUNS:
        # A fresh Structure per run, as DynaPIN builds a fresh one per frame.
        analyzer = ia.InteractionAnalyzer(load(pdb_path))
        for name, kwargs in calls:
            getattr(analyzer, name)(**kwargs)
        table = analyzer.itable._table
        table = table.sort_values(list(table.columns)).reset_index(drop=True)
        out.write("TABLE %s rows=%d cols=%s\n"
                  % (tag, len(table), ",".join(table.columns)))
        out.write(table.to_csv(index=False))


def main(pdb_path, out_path):
    with open(out_path, "w") as out:
        write_neighbours(load(pdb_path), out)
        write_tables(pdb_path, out)
    print("%s -> %s" % (pdb_path, out_path))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
