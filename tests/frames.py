"""Analyse a short, synthetic trajectory -- in one process, or one frame per process.

test_frames.py runs this twice and compares the two transcripts. Both modes must see
exactly the same coordinates, so the jitter applied to a frame is drawn from a seed
built only from the structure's name and the frame number, never from a running
counter or from Python's own hash.

Usage:
    python frames.py --out FILE --frames N [--one-per-process] NAME [NAME ...]
    python frames.py --single NAME INDEX          (used internally by the above)
"""

import argparse
import pathlib
import subprocess
import sys
import warnings
import zlib

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from openmm.app import PDBFile  # noqa: E402
from openmm.unit import nanometer  # noqa: E402

import interfacea as ia  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"

# How far an atom is allowed to wander, in nanometres. Small enough that the structure
# stays a structure, large enough that contacts appear and disappear between frames --
# which is the whole point, since a stale cache would keep answering for frame 0.
JITTER = 0.02


def seed_for(name, index):
    """A seed that depends only on the structure and the frame number."""
    return zlib.crc32(("%s:%d" % (name, index)).encode()) & 0xFFFFFFFF


def analyse(name, index, out):
    pdb = PDBFile(str(DATA / (name + ".pdb")))
    base = np.array(pdb.positions.value_in_unit(nanometer))

    if index == 0:
        moved = base  # frame 0 is the input itself
    else:
        rng = np.random.default_rng(seed_for(name, index))
        moved = base + rng.normal(0.0, JITTER, base.shape)

    pdb.positions = moved * nanometer
    pdb.topology.createDisulfideBonds(pdb.positions)

    analyzer = ia.InteractionAnalyzer(ia.Structure("frame.pdb", pdb))
    analyzer.get_hbonds(strict=True)
    analyzer.get_hydrophobic()
    analyzer.get_ionic()

    table = analyzer.itable._table
    table = table.sort_values(list(table.columns)).reset_index(drop=True)
    out.write("FRAME %s %d rows=%d\n" % (name, index, len(table)))
    out.write(table.to_csv(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--out")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--one-per-process", action="store_true")
    parser.add_argument("--single", nargs=2, metavar=("NAME", "INDEX"))
    args = parser.parse_args(argv)

    # The internal mode: one frame, straight to stdout, from a cold cache.
    if args.single:
        analyse(args.single[0], int(args.single[1]), sys.stdout)
        return

    if not args.out or not args.names:
        parser.error("--out and at least one structure name are required")

    with open(args.out, "w") as out:
        for name in args.names:
            for index in range(args.frames):
                if args.one_per_process:
                    result = subprocess.run(
                        [sys.executable, __file__, "--single", name, str(index)],
                        check=True, capture_output=True, text=True,
                    )
                    out.write(result.stdout)
                else:
                    analyse(name, index, out)


if __name__ == "__main__":
    main()
