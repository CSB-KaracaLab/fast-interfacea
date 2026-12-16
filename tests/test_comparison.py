"""Comparing two networks: what changed, and what only looks like it changed.

The arithmetic is checked against tables written by hand, where the answer is known
by inspection. The rest of the file is about the two ways a comparison lies -- a
structure numbered differently, and a network that moves on its own when nothing has
happened -- because a module that reports those as findings is worse than no module.
"""

import logging
import warnings

warnings.filterwarnings("ignore")

import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from interfacea.compare import (  # noqa: E402
    NetworkComparisonError,
    compare,
    split_half_floor,
)
from interfacea.network import InteractionNetwork  # noqa: E402

COLUMNS = ["itype", "chain_a", "chain_b", "resname_a", "resname_b",
           "resid_a", "resid_b", "atom_a", "atom_b"]


def table(*rows):
    """A table in the shape interfacea produces, from shorthand.

    Each row is (itype, 'CHAIN/RESNAME/RESID', 'CHAIN/RESNAME/RESID'); the atom names
    are filled in, since nothing here depends on them.
    """

    built = []
    for itype, left, right in rows:
        chain_a, name_a, id_a = left.split("/")
        chain_b, name_b, id_b = right.split("/")
        built.append([itype, chain_a, chain_b, name_a, name_b,
                      int(id_a), int(id_b), "CA", "CB"])
    return pd.DataFrame(built, columns=COLUMNS)


def network(*rows, **kwargs):
    return InteractionNetwork.from_table(table(*rows), **kwargs)


def trajectory(frames, **kwargs):
    return InteractionNetwork.from_tables([table(*rows) for rows in frames], **kwargs)


# --------------------------------------------------------------- the set algebra

def test_gained_lost_and_kept():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"),
                   ("hydrophobic", "A/LEU/11", "B/VAL/21"))
    right = network(("hbond", "A/ARG/10", "B/ASP/20"),
                    ("hydrophobic", "A/ILE/12", "B/VAL/21"))

    change = compare(left, right, labels=("before", "after"))

    assert change.counts() == {"gained": 1, "lost": 1, "kept": 1}
    assert change.jaccard == pytest.approx(1 / 3.0)

    status = {(row["resid_a"], row["resid_b"]): row["status"]
              for row in change.edge_rows}
    assert status == {("10", "20"): "kept",
                      ("11", "21"): "lost",
                      ("12", "21"): "gained"}


def test_an_unchanged_network_scores_one():
    rows = [("hbond", "A/ARG/10", "B/ASP/20"),
            ("hydrophobic", "A/LEU/11", "B/VAL/21")]
    change = compare(network(*rows), network(*rows))

    assert change.jaccard == 1.0
    assert change.weighted_jaccard == 1.0
    assert all(row["delta"] == 0 for row in change.edge_rows)


def test_a_contact_that_only_weakens_is_kept_but_not_unchanged():
    """The case a set comparison cannot see, and the reason for two Jaccards."""

    pair = ("hydrophobic", "A/LEU/11", "B/VAL/21")
    other = ("hbond", "A/ARG/10", "B/ASP/20")
    # Four frames each. The contact holds throughout the first run and in one frame
    # of the second; the other contact never breaks in either.
    left = trajectory([[pair, other]] * 4)
    right = trajectory([[pair, other]] + [[other]] * 3)

    change = compare(left, right, labels=("before", "after"))

    # Nothing was gained and nothing was lost, so the set comparison says they match.
    assert change.jaccard == 1.0
    assert change.counts() == {"gained": 0, "lost": 0, "kept": 2}
    # Weighting by persistence finds what the set missed.
    assert change.weighted_jaccard == pytest.approx((1.0 + 0.25) / (1.0 + 1.0))

    worst = change.edge_rows[0]
    assert (worst["resid_a"], worst["resid_b"]) == ("11", "21")
    assert worst["persistence_a"] == pytest.approx(1.0)
    assert worst["persistence_b"] == pytest.approx(0.25)
    assert worst["delta"] == pytest.approx(-0.75)
    assert worst["direction"] == "down"


def test_edges_are_ranked_by_how_far_they_moved():
    left = trajectory([[("hbond", "A/ARG/10", "B/ASP/20"),
                        ("hbond", "A/LEU/11", "B/VAL/21")]] * 4)
    right = trajectory([[("hbond", "A/ARG/10", "B/ASP/20"),
                         ("hbond", "A/LEU/11", "B/VAL/21")]] +
                       [[("hbond", "A/LEU/11", "B/VAL/21")]] * 3)

    deltas = [abs(row["delta"]) for row in compare(left, right).edge_rows]
    assert deltas == sorted(deltas, reverse=True)


def test_residues_carry_their_weighted_degree():
    left = trajectory([[("hbond", "A/ARG/10", "B/ASP/20"),
                        ("hbond", "A/ARG/10", "B/VAL/21")]] * 4)
    right = trajectory([[("hbond", "A/ARG/10", "B/ASP/20"),
                         ("hbond", "A/ARG/10", "B/VAL/21")]] +
                       [[("hbond", "A/ARG/10", "B/ASP/20")]] * 3)

    rows = {(r["chain"], r["resid"]): r for r in compare(left, right).residue_rows}
    arg = rows[("A", "10")]
    # Two contacts throughout, against one throughout and one in a quarter of the run.
    assert arg["degree_a"] == 2 and arg["degree_b"] == 2
    assert arg["strength_a"] == pytest.approx(2.0)
    assert arg["strength_b"] == pytest.approx(1.25)
    assert arg["delta"] == pytest.approx(-0.75)
    assert arg["status"] == "kept"


# ---------------------------------------------------------------------- the traps

def test_two_numberings_are_refused():
    """The failure this module exists to prevent: 'everything changed'."""

    left = network(("hbond", "A/ARG/10", "B/ASP/20"),
                   ("hbond", "A/LEU/11", "B/VAL/21"))
    # The same complex, with chain B numbered from its deposited start instead.
    right = network(("hbond", "A/ARG/10", "B/ASP/120"),
                    ("hbond", "A/LEU/11", "B/VAL/121"))

    with pytest.raises(NetworkComparisonError) as raised:
        compare(left, right, labels=("fixer", "deposited"))

    message = str(raised.value)
    assert "chain B" in message
    assert "20-21" in message and "120-121" in message
    # Chain A matches residue for residue, which is exactly why a whole-structure
    # check would have let this through.
    assert "chain A" not in message


def test_a_refused_comparison_can_be_insisted_on(caplog):
    left = network(("hbond", "A/ARG/10", "B/ASP/20"),
                   ("hbond", "A/ARG/10", "B/ASP/21"),
                   ("hbond", "A/ARG/10", "B/ASP/22"))
    right = network(("hbond", "A/ARG/10", "B/ASP/120"),
                    ("hbond", "A/ARG/10", "B/ASP/121"),
                    ("hbond", "A/ARG/10", "B/ASP/122"))

    with caplog.at_level(logging.WARNING):
        change = compare(left, right, strict=False)

    assert change.jaccard == 0.0
    assert "numbered differently" in caplog.text


def test_a_contact_that_moved_one_residue_along_is_not_a_renumbering():
    """The guard has to let a real finding through, and this is the smallest one."""

    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/ARG/10", "B/VAL/21"))

    change = compare(left, right)
    assert change.counts() == {"gained": 1, "lost": 1, "kept": 0}


def test_a_mutation_is_one_residue_that_changed():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/HIS/10", "B/ASP/20"))

    change = compare(left, right, labels=("wild type", "R10H"))

    # Matched on chain and number, so the contact survived and the residue is flagged.
    assert change.counts() == {"gained": 0, "lost": 0, "kept": 1}
    mutated = [r for r in change.residue_rows if r["mutated"]]
    assert len(mutated) == 1
    assert (mutated[0]["resname_a"], mutated[0]["resname_b"]) == ("ARG", "HIS")
    assert "ARG>HIS" in change.summary()


def test_matching_on_the_name_too_splits_a_mutation_in_two():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/HIS/10", "B/ASP/20"))

    change = compare(left, right, match_on="residue")

    assert change.counts() == {"gained": 1, "lost": 1, "kept": 0}


def test_swapped_chain_labels_are_recovered():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"),
                   ("hydrophobic", "A/LEU/11", "B/VAL/21"))
    swapped = _relabel(left, {"A": "B", "B": "A"})

    # The same interface, labelled the other way round, shares no residue at all --
    # which is caught rather than reported as a complete turnover of the interface.
    with pytest.raises(NetworkComparisonError):
        compare(left, swapped)

    recovered = compare(left, swapped, chain_map="auto")
    assert recovered.jaccard == 1.0
    assert recovered.chain_map == {"A": "B", "B": "A"}


def test_chains_already_labelled_the_same_way_are_left_alone():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    assert compare(left, left, chain_map="auto").chain_map == {}


def test_chains_cannot_be_mapped_when_there_are_different_numbers_of_them():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/ARG/10", "B/ASP/20"),
                    ("hbond", "A/ARG/10", "C/ASP/30"))

    with pytest.raises(NetworkComparisonError):
        compare(left, right, chain_map="auto")


def test_networks_with_no_residue_in_common_are_refused():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "C/ARG/10", "D/ASP/20"))

    with pytest.raises(NetworkComparisonError):
        compare(left, right)


# ----------------------------------------------------------------- the noise floor

def test_a_run_that_never_changes_has_a_floor_of_one():
    rows = [("hbond", "A/ARG/10", "B/ASP/20"),
            ("hydrophobic", "A/LEU/11", "B/VAL/21")]
    floor = split_half_floor(trajectory([rows] * 10), replicates=5)

    assert floor.replicates == 5
    assert floor.frames == 10
    assert floor.median == 1.0


def test_a_flickering_run_does_not():
    """Half the frames against the other half, with nothing but sampling between."""

    steady = ("hbond", "A/ARG/10", "B/ASP/20")
    frames = [[steady, ("hydrophobic", "A/LEU/%d" % n, "B/VAL/21")]
              for n in range(11, 21)]
    floor = split_half_floor(trajectory(frames), replicates=10)

    # Every frame holds a contact no other frame holds, so the two halves can never
    # agree on more than the steady one.
    assert floor.median < 0.5
    assert floor.quantile(0.05) <= floor.median <= floor.quantile(0.95)


def test_the_floor_is_the_same_on_every_run():
    frames = [[("hbond", "A/ARG/10", "B/ASP/%d" % (20 + n % 3))] for n in range(8)]
    first = split_half_floor(trajectory(frames), replicates=6)
    second = split_half_floor(trajectory(frames), replicates=6)
    assert first.jaccard == second.jaccard


def test_a_floor_needs_frames_to_split():
    with pytest.raises(NetworkComparisonError):
        split_half_floor(trajectory([[("hbond", "A/ARG/10", "B/ASP/20")]] * 3))


def test_a_graph_that_kept_no_frames_cannot_be_resampled():
    handed_a_graph = InteractionNetwork(nx.Graph(), frames=10, name="hand built")
    with pytest.raises(NetworkComparisonError):
        split_half_floor(handed_a_graph)


def test_a_comparison_is_read_against_its_floor():
    rows = [("hbond", "A/ARG/10", "B/ASP/20")]
    floor = split_half_floor(trajectory([rows] * 8), replicates=5)

    unchanged = compare(network(*rows), network(*rows))
    assert "inside the floor" in unchanged.against(floor)

    moved = compare(network(*rows), network(("hbond", "A/ARG/10", "B/VAL/21")))
    assert "below the floor" in moved.against(floor)
    assert "floor" in moved.summary(floor=floor)


def test_a_jaccard_without_a_floor_says_so():
    rows = [("hbond", "A/ARG/10", "B/ASP/20")]
    assert "not measured" in compare(network(*rows), network(*rows)).summary()


# --------------------------------------------------------------------- the picture

def test_the_difference_is_drawn_by_what_happened_to_each_contact():
    left = trajectory([[("hbond", "A/ARG/10", "B/ASP/20"),
                        ("hbond", "A/LEU/11", "B/VAL/21"),
                        ("hbond", "A/ILE/12", "B/VAL/21")]] * 4)
    right = trajectory([[("hbond", "A/ARG/10", "B/ASP/20"),
                         ("hbond", "A/LEU/11", "B/VAL/21"),
                         ("hbond", "A/TYR/13", "B/VAL/21")]] +
                       [[("hbond", "A/ARG/10", "B/ASP/20"),
                         ("hbond", "A/TYR/13", "B/VAL/21")]] * 3)

    drawn = compare(left, right, labels=("before", "after")).to_network()
    movements = {frozenset((a.split(":")[1], b.split(":")[1])): data["types"][0]
                 for a, b, data in drawn.graph.edges(data=True)}

    assert movements[frozenset(("ARG10", "ASP20"))] == "unchanged"
    assert movements[frozenset(("LEU11", "VAL21"))] == "weaker"
    assert movements[frozenset(("ILE12", "VAL21"))] == "lost"
    assert movements[frozenset(("TYR13", "VAL21"))] == "gained"


def test_the_drawing_is_as_thick_as_the_change():
    left = trajectory([[("hbond", "A/ARG/10", "B/ASP/20")]] * 4)
    right = trajectory([[("hbond", "A/ARG/10", "B/ASP/20")]] +
                       [[("hbond", "A/LEU/11", "B/VAL/21")]] * 3)

    drawn = compare(left, right).to_network().graph
    assert drawn["A:ARG10"]["B:ASP20"]["weight"] == pytest.approx(0.75)


def test_a_mutated_residue_is_marked_in_the_drawing():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/HIS/10", "B/ASP/20"))

    labels = {data["label"] for _, data in
              compare(left, right).to_network().graph.nodes(data=True)}
    assert "ARG10*" in labels


def test_two_single_structures_get_no_redundant_note():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/ARG/10", "B/VAL/21"))

    drawn = compare(left, right).to_network().graph
    assert all(data["note"] == "" for _, _, data in drawn.edges(data=True))


def test_a_trajectory_comparison_says_both_persistences():
    left = trajectory([[("hbond", "A/ARG/10", "B/ASP/20")]] * 4)
    right = trajectory([[("hbond", "A/ARG/10", "B/ASP/20")]] +
                       [[("hbond", "A/LEU/11", "B/VAL/21")]] * 3)

    note = compare(left, right, labels=("wild", "mut")).to_network() \
        .graph["A:ARG10"]["B:ASP20"]["note"]
    assert "wild 100%" in note and "mut 25%" in note


def test_the_page_is_one_file_and_says_what_it_is_showing():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/ARG/10", "B/VAL/21"))

    page = compare(left, right, labels=("before", "after")).to_html()

    assert page.startswith("<!DOCTYPE html>")
    assert "src=\"http" not in page and "href=\"http" not in page
    assert "Minimum change" in page
    assert "gained in after" in page
    # The nodes give up their colour on this page, so the edges can have it.
    assert "#454B54" in page


def test_the_page_comes_out_the_same_way_twice(tmp_path):
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/ARG/10", "B/VAL/21"))
    change = compare(left, right)

    first = tmp_path / "one.html"
    second = tmp_path / "two.html"
    change.to_html(str(first))
    change.to_html(str(second))
    assert first.read_text() == second.read_text()


def test_an_ordinary_network_is_unaffected_by_any_of_this():
    """The page the comparison borrows still has to say what it always said."""

    page = network(("hbond", "A/ARG/10", "B/ASP/20")).to_html()

    assert "Minimum persistence" in page
    assert "single structure" in page
    # No wording overrides and no slate: the chains keep their own colours.
    assert '"vocabulary": {}' in page
    assert "#454B54" not in page


# ------------------------------------------------------------------------ the frame

def test_the_tables_come_out_as_dataframes():
    left = network(("hbond", "A/ARG/10", "B/ASP/20"))
    right = network(("hbond", "A/ARG/10", "B/VAL/21"))
    change = compare(left, right)

    assert list(change.edges.columns)[:4] == ["chain_a", "resid_a", "resname_a",
                                              "chain_b"]
    assert len(change.edges) == 2
    assert len(change.residues) == 3
    assert set(change.residues["status"]) == {"kept", "lost", "gained"}


def _relabel(net, mapping):
    """The same network with its chains renamed, for the swapped-labels tests."""

    graph = nx.Graph()
    keys = {}
    for key, data in net.graph.nodes(data=True):
        chain = mapping[data["chain"]]
        keys[key] = "%s:%s%s" % (chain, data["resname"], data["resid"])
        graph.add_node(keys[key], chain=chain, resname=data["resname"],
                       resid=data["resid"], label=data["label"])
    for a, b, data in net.graph.edges(data=True):
        graph.add_edge(keys[a], keys[b], **dict(data))
    return InteractionNetwork(graph, frames=net.frames, name="relabelled")
