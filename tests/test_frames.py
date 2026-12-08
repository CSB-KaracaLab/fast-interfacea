"""The case a cache could actually break: many frames in one process.

The functional-group match cache lives at module level, so it survives from frame to
frame and from structure to structure. Coordinates move between frames while the
topology stays put, which is precisely when a stale cache would go unnoticed -- the
key would still match, and the answer would be the one computed for the old geometry.
Two different structures go through the same process as well, so a key collision
between them would surface here too.

The guard is that the cache is keyed on the residue's bond graph and elements, which
no coordinate change touches, and that `match()` reads no coordinates at all. This
test is the empirical half of that argument: it checks that running the frames in one
process gives the same tables as running each frame in a process of its own.
"""

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

FRAME_COUNT = 5
STRUCTURES = ["1ycr_prepped", "2nla_prepped"]

# Run the frames two ways and compare the transcripts. `--one-per-process` restarts
# the interpreter for every frame, so its cache is always cold.
RUNNER = HERE / "frames.py"


def _run(args):
    result = subprocess.run([sys.executable, str(RUNNER)] + args,
                            check=True, capture_output=True, text=True)
    return result.stdout


def test_cache_survives_moving_coordinates(tmp_path):
    shared = tmp_path / "shared.txt"
    cold = tmp_path / "cold.txt"

    _run(["--out", str(shared), "--frames", str(FRAME_COUNT)] + STRUCTURES)
    _run(["--out", str(cold), "--frames", str(FRAME_COUNT),
          "--one-per-process"] + STRUCTURES)

    assert shared.read_text() == cold.read_text(), (
        "analysing several frames in one process gave different tables from "
        "analysing each frame on its own -- the match cache is holding stale answers"
    )
