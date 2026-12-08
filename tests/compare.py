"""Compare two dumps produced by dump.py.

Most of a dump has to match byte for byte. One part cannot, and not because of
anything this package changed: upstream interfacea builds the list of charged atoms
in `interactions.py` by iterating over a `set` of OpenMM `Atom` objects. Those
objects do not define `__hash__`, so Python falls back to the identity hash, and the
iteration order follows the addresses the objects happened to land on. When a residue
pair has more than one atom pair close enough to count as ionic, which of them gets
written into the table -- and which partner is written first -- therefore changes from
one interpreter run to the next.

This is easy to confirm: run dump.py twice over the same structure with the same
upstream build, and the `intra` tables differ in exactly the same way. The test suite
keeps the two cases apart instead of papering over them:

  * the strict sections (`neighbors`, `dynapin`, `loose`) must be identical, and
  * the `intra` section must describe the same set of interactions, where an
    interaction is an unordered pair -- `(ARG 166 NH2, ASP 105 OD1)` is the same
    contact as `(ASP 105 OD1, ARG 166 NH2)`.

So a real regression in the `intra` section -- a lost contact, a spurious one, a wrong
atom -- still fails the comparison; only the orientation upstream is free to flip is
allowed to differ.
"""

from collections import Counter

STRICT_SECTIONS = ("neighbors", "dynapin", "loose")
UNORDERED_SECTIONS = ("intra",)

# The dump's table columns, in the order dump.py writes them.
ITYPE, CHAIN_A, CHAIN_B, RESNAME_A, RESNAME_B, RESID_A, RESID_B, ATOM_A, ATOM_B = range(9)


def read_sections(path):
    """Split a dump into {section name: [lines]}."""
    sections, current = {}, None
    with open(path) as handle:
        for line in handle:
            if line.startswith("NEIGH "):
                sections.setdefault("neighbors", []).append(line)
            elif line.startswith("TABLE "):
                current = line.split()[1]
                sections[current] = []
            elif current is not None:
                sections[current].append(line)
    return sections


def as_unordered_pairs(lines):
    """Turn table rows into a multiset of orientation-free interactions."""
    pairs = Counter()
    for line in lines:
        fields = line.rstrip("\n").split(",")
        if len(fields) < 9 or fields[ITYPE] == "itype":
            continue  # the header row, or a line that is not a table row
        left = (fields[CHAIN_A], fields[RESNAME_A], fields[RESID_A], fields[ATOM_A])
        right = (fields[CHAIN_B], fields[RESNAME_B], fields[RESID_B], fields[ATOM_B])
        pairs[(fields[ITYPE],) + tuple(sorted([left, right]))] += 1
    return pairs


def differences(reference_path, candidate_path):
    """Return a list of human-readable problems; empty means the two agree."""
    reference = read_sections(reference_path)
    candidate = read_sections(candidate_path)
    problems = []

    missing = set(reference) ^ set(candidate)
    if missing:
        problems.append("sections differ: %s" % sorted(missing))
        return problems

    for name in STRICT_SECTIONS:
        if reference.get(name) != candidate.get(name):
            problems.append(
                "section %r is not identical (%d vs %d lines)"
                % (name, len(reference.get(name, [])), len(candidate.get(name, [])))
            )

    for name in UNORDERED_SECTIONS:
        want = as_unordered_pairs(reference.get(name, []))
        got = as_unordered_pairs(candidate.get(name, []))
        if want != got:
            only_want = list((want - got).items())[:5]
            only_got = list((got - want).items())[:5]
            problems.append(
                "section %r describes different interactions\n"
                "  only in reference: %s\n"
                "  only in candidate: %s" % (name, only_want, only_got)
            )

    return problems


if __name__ == "__main__":
    import sys

    found = differences(sys.argv[1], sys.argv[2])
    for problem in found:
        print(problem)
    print("DIFFERENT" if found else "EQUIVALENT")
    sys.exit(1 if found else 0)
