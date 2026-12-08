"""fast-interfacea must agree with upstream interfacea, structure by structure.

`reference/` holds dumps produced by dump.py running against an unmodified upstream
checkout. This test runs the same dump against whatever `interfacea` is importable --
which, in this repository, is the optimised one -- and compares the two with the rules
compare.py sets out.

Regenerate the references only when upstream itself changes, never to make a failing
test pass; `reference/README.md` says how.
"""

import pathlib
import subprocess
import sys

import pytest

from compare import differences

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
REFERENCE = HERE / "reference"

# Smallest first, so a broken build fails quickly rather than after the big one.
STRUCTURES = ["1ycr_prepped", "2nla_prepped", "2a9k_prepped", "6m0j_prepped"]


@pytest.mark.parametrize("name", STRUCTURES)
def test_matches_upstream(name, tmp_path):
    reference = REFERENCE / (name + ".txt")
    assert reference.is_file(), "no reference dump for %s" % name

    produced = tmp_path / (name + ".txt")
    # A subprocess, not an import, so that each structure starts from a cold cache
    # and nothing a previous structure left behind can mask a stale entry.
    subprocess.run(
        [sys.executable, str(HERE / "dump.py"), str(DATA / (name + ".pdb")), str(produced)],
        check=True,
    )

    problems = differences(reference, produced)
    assert not problems, "\n".join(problems)
