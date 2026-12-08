"""Time the analyses DynaPIN runs per trajectory frame.

The measurement deliberately includes building the `Structure`, because that is what
a trajectory costs: one fresh Structure and one fresh InteractionAnalyzer per frame.
The best of several repeats is reported rather than the mean -- the slow repeats are
the machine being busy, and the fastest is the closest estimate of the real cost.

Note that the first repeat warms the functional-group cache, which is exactly how the
package behaves on a real trajectory: frame 1 pays, frames 2..N do not. Pass
`--cold` to clear the cache before every repeat and see the unwarmed cost instead.

Usage:
    python benchmark.py                       # every bundled structure
    python benchmark.py 1ycr_prepped --repeats 5
"""

import argparse
import pathlib
import time
import warnings

warnings.filterwarnings("ignore")

from openmm.app import PDBFile  # noqa: E402

import interfacea as ia  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"

DEFAULT_STRUCTURES = ["1ycr_prepped", "2nla_prepped", "2a9k_prepped", "6m0j_prepped"]


def clear_cache():
    """Empty the match cache, if this build has one (upstream does not)."""
    try:
        from interfacea.functional_groups import clear_match_cache
    except ImportError:
        return False
    clear_match_cache()
    return True


def one_frame(pdb):
    analyzer = ia.InteractionAnalyzer(ia.Structure("frame.pdb", pdb))
    analyzer.get_hbonds(strict=True)
    analyzer.get_hydrophobic()
    analyzer.get_ionic()


def time_structure(name, repeats, cold):
    pdb = PDBFile(str(DATA / (name + ".pdb")))
    pdb.topology.createDisulfideBonds(pdb.positions)
    residues = pdb.topology.getNumResidues()

    best = None
    for _ in range(repeats):
        if cold:
            clear_cache()
        start = time.perf_counter()
        one_frame(pdb)
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return residues, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cold", action="store_true",
                        help="clear the match cache before every repeat")
    args = parser.parse_args()

    names = args.names or DEFAULT_STRUCTURES
    has_cache = clear_cache()
    print("build: %s cache" % ("with the match" if has_cache else "without a match"))
    print("%-16s %9s %12s" % ("structure", "residues", "seconds"))
    for name in names:
        residues, best = time_structure(name, args.repeats, args.cold)
        print("%-16s %9d %12.3f" % (name, residues, best))


if __name__ == "__main__":
    main()
