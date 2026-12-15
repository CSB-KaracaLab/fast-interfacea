"""The network module turns a table into a graph and a page; both have to be right.

Two separate claims are checked here. The graph is the one that carries meaning --
who touches whom, and for how much of the trajectory -- so it is built from tables
written by hand, where the right answer is known by inspection rather than by running
the analysis. The page is checked for the properties that make it usable at all: it
must be one file with nothing fetched from the network, and it must come out the same
way twice.
"""

import json
import pathlib
import re
import warnings

warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from interfacea.network import (  # noqa: E402
    InteractionNetwork,
    InteractionNetworkError,
)

COLUMNS = ["itype", "chain_a", "chain_b", "resname_a", "resname_b",
           "resid_a", "resid_b", "atom_a", "atom_b"]


def table(*rows):
    """A table in the shape interfacea produces, from (itype, a, b) shorthand.

    Each residue is written 'CHAIN/RESNAME/RESID'.
    """

    built = []
    for itype, left, right, atom_a, atom_b in rows:
        chain_a, name_a, id_a = left.split("/")
        chain_b, name_b, id_b = right.split("/")
        built.append([itype, chain_a, chain_b, name_a, name_b,
                      int(id_a), int(id_b), atom_a, atom_b])
    return pd.DataFrame(built, columns=COLUMNS)


# ------------------------------------------------------------------- the graph

def test_one_structure_gives_one_edge_per_pair():
    frame = table(
        ("hbond", "A/ARG/10", "B/ASP/20", "NH1", "OD1"),
        # The same residue pair again, through a different atom pair. One contact,
        # not two: the network is between residues.
        ("hbond", "A/ARG/10", "B/ASP/20", "NH2", "OD2"),
        ("ionic", "A/ARG/10", "B/ASP/20", "NH1", "OD1"),
        ("hydrophobic", "A/LEU/11", "B/VAL/21", "CD1", "CG1"),
    )
    graph = InteractionNetwork.from_table(frame).to_graph()

    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 2

    edge = graph["A:ARG10"]["B:ASP20"]
    assert edge["types"] == ["hbond", "ionic"]
    # A single structure: everything present is present in all of it.
    assert edge["persistence"] == {"hbond": 1.0, "ionic": 1.0}
    assert edge["weight"] == 1.0


def test_persistence_is_the_fraction_of_frames():
    present = table(("hbond", "A/ARG/10", "B/ASP/20", "NH1", "OD1"),
                    ("hbond", "A/LEU/11", "B/VAL/21", "N", "O"))
    absent = table(("hbond", "A/LEU/11", "B/VAL/21", "N", "O"))

    # The ARG-ASP contact is in one frame of four; LEU-VAL is in all four.
    network = InteractionNetwork.from_tables([present, absent, absent, absent])
    graph = network.to_graph()

    assert network.frames == 4
    assert graph["A:ARG10"]["B:ASP20"]["persistence"]["hbond"] == 0.25
    assert graph["A:LEU11"]["B:VAL21"]["persistence"]["hbond"] == 1.0


def test_a_pair_written_either_way_round_is_one_edge():
    """Frame to frame, interfacea can write the same contact in either order."""
    forwards = table(("hbond", "A/ARG/10", "B/ASP/20", "NH1", "OD1"))
    backwards = table(("hbond", "B/ASP/20", "A/ARG/10", "OD1", "NH1"))

    graph = InteractionNetwork.from_tables([forwards, backwards]).to_graph()

    assert graph.number_of_edges() == 1
    assert graph["A:ARG10"]["B:ASP20"]["persistence"]["hbond"] == 1.0


def test_interchain_only_drops_contacts_inside_a_chain():
    frame = table(("hbond", "A/ARG/10", "B/ASP/20", "NH1", "OD1"),
                  ("hbond", "A/ARG/10", "A/GLU/30", "NH2", "OE1"))

    everything = InteractionNetwork.from_table(frame).to_graph()
    across = InteractionNetwork.from_table(frame, interchain_only=True).to_graph()

    assert everything.number_of_edges() == 2
    assert across.number_of_edges() == 1
    assert "A:GLU30" not in across


def test_a_residue_does_not_interact_with_itself():
    frame = table(("hbond", "A/ARG/10", "A/ARG/10", "NH1", "O"))
    graph = InteractionNetwork.from_table(frame).to_graph()
    assert graph.number_of_edges() == 0


def test_dynapin_column_names_are_understood():
    """DynaPIN merges resname and resid before writing its CSV."""
    frame = pd.DataFrame(
        [["hbond", "A", "B", "ARG166", "ASP105", "NH1", "OD1"]],
        columns=["itype", "chain_a", "chain_b", "residue_a", "residue_b",
                 "atom_a", "atom_b"],
    )
    graph = InteractionNetwork.from_table(frame).to_graph()

    assert set(graph.nodes) == {"A:ARG166", "B:ASP105"}
    assert graph.nodes["A:ARG166"]["resname"] == "ARG"
    assert graph.nodes["A:ARG166"]["resid"] == "166"


def test_an_insertion_code_stays_with_the_number():
    frame = pd.DataFrame(
        [["hbond", "A", "B", "ASP581A", "ARG12", "OD1", "NH1"]],
        columns=["itype", "chain_a", "chain_b", "residue_a", "residue_b",
                 "atom_a", "atom_b"],
    )
    graph = InteractionNetwork.from_table(frame).to_graph()
    assert graph.nodes["A:ASP581A"]["resname"] == "ASP"
    assert graph.nodes["A:ASP581A"]["resid"] == "581A"


def test_a_table_without_the_columns_says_so():
    frame = pd.DataFrame([[1, 2]], columns=["left", "right"])
    with pytest.raises(InteractionNetworkError):
        InteractionNetwork.from_table(frame)


def test_reads_a_per_frame_csv(tmp_path):
    rows = []
    for frame_index in range(4):
        rows.append([frame_index, "hbond", "A", "B", "LEU11", "VAL21", "N", "O"])
        if frame_index == 0:
            rows.append([frame_index, "ionic", "A", "B", "ARG10", "ASP20", "NH1", "OD1"])
    path = tmp_path / "int_pairwise_trajectory.csv"
    pd.DataFrame(rows, columns=["Frame", "itype", "chain_a", "chain_b",
                                "residue_a", "residue_b", "atom_a", "atom_b"]
                 ).to_csv(path, index=False)

    network = InteractionNetwork.from_csv(path)
    graph = network.to_graph()

    assert network.frames == 4
    assert graph["A:ARG10"]["B:ASP20"]["weight"] == 0.25
    assert graph["A:LEU11"]["B:VAL21"]["weight"] == 1.0


# -------------------------------------------------------------------- the page

def sample_network():
    return InteractionNetwork.from_tables(
        [table(("hbond", "A/ARG/10", "B/ASP/20", "NH1", "OD1"),
               ("hydrophobic", "A/LEU/11", "B/VAL/21", "CD1", "CG1")),
         table(("hbond", "A/ARG/10", "B/ASP/20", "NH1", "OD1"))],
        name="demo")


def test_the_page_fetches_nothing():
    """One file means one file: no CDN, no font, no library, no image."""
    html = sample_network().to_html()

    assert "<script src" not in html.lower()
    assert "<link" not in html.lower()
    assert "@import" not in html
    # Any absolute URL at all would be something the page goes out to fetch. The
    # XML namespace is the one unavoidable http:// in an inline SVG document.
    urls = [u for u in re.findall(r"https?://[^\s\"'<>)]+", html)
            if not u.startswith("http://www.w3.org/")]
    assert urls == [], urls


def test_the_page_carries_the_data_it_draws():
    network = sample_network()
    html = network.to_html()

    payload = json.loads(re.search(r"var DATA = (\{.*?\});", html, re.S).group(1)
                         .replace("<\\/", "</"))
    assert payload["frames"] == 2
    assert {n["id"] for n in payload["nodes"]} == {
        "A:ARG10", "A:LEU11", "B:ASP20", "B:VAL21"}
    assert payload["chains"] == ["A", "B"]
    assert sorted(payload["types"]) == ["hbond", "hydrophobic"]
    # Every node has somewhere to be drawn.
    assert all("x" in n and "y" in n for n in payload["nodes"])


def test_nothing_in_the_data_can_close_the_script_element():
    frame = pd.DataFrame(
        [["hbond", "A", "B", "</script><b>x", "ASP20", "NH1", "OD1"]],
        columns=["itype", "chain_a", "chain_b", "residue_a", "residue_b",
                 "atom_a", "atom_b"],
    )
    html = InteractionNetwork.from_table(frame).to_html()
    assert "</script><b>" not in html
    assert "<\\/script>" in html


def test_the_same_network_draws_the_same_way_twice():
    """A figure that moves every time it is redrawn is not a figure."""
    first = sample_network().to_html()
    second = sample_network().to_html()
    assert first == second


def test_the_spring_layout_is_seeded():
    network = sample_network()
    assert network.to_html(layout="spring") == network.to_html(layout="spring")


def test_two_chains_get_two_columns():
    network = sample_network()
    payload = network._payload("auto", 900, 700)
    assert payload["layout"] == "bipartite"

    columns = {}
    for node in payload["nodes"]:
        columns.setdefault(node["chain"], set()).add(node["x"])
    # Each chain sits on one vertical line, and the two lines are not the same one.
    assert all(len(xs) == 1 for xs in columns.values())
    assert len({next(iter(xs)) for xs in columns.values()}) == 2


def test_writing_to_a_file_writes_what_it_returns(tmp_path):
    path = tmp_path / "network.html"
    returned = sample_network().to_html(path)
    assert path.read_text() == returned
    assert returned.startswith("<!DOCTYPE html>")


def test_notebooks_get_the_page_in_an_iframe():
    network = sample_network()
    inline = network._repr_html_()

    # Not the raw document: the page styles `body` and `*`, and a notebook never
    # runs a <script> it was handed as innerHTML.
    assert inline.startswith("<iframe ")
    assert "<!DOCTYPE" not in inline
    assert "srcdoc=" in inline
    assert "sandbox=" in inline

    # The whole page is in there, escaped.
    page = network.to_html()
    assert page.replace("&", "&amp;").replace("<", "&lt;") \
               .replace(">", "&gt;").replace('"', "&quot;") in inline


def test_the_notebook_frame_grows_with_a_tall_network():
    short = InteractionNetwork.from_table(table(
        ("hydrophobic", "A/ALA/1", "B/LEU/9", "CB", "CD1"),
    ))
    tall = InteractionNetwork.from_table(table(*[
        ("hydrophobic", "A/ALA/%d" % i, "B/LEU/%d" % (100 + i), "CB", "CD1")
        for i in range(1, 61)
    ]))

    def frame_height(network):
        # The style attribute, not the page inside srcdoc, which has heights of
        # its own.
        match = re.search(r"max-width: \d+px; height: (\d+)px",
                          network._repr_html_())
        return int(match.group(1))

    assert frame_height(tall) > frame_height(short)


def test_no_tables_is_an_error():
    with pytest.raises(InteractionNetworkError):
        InteractionNetwork.from_tables([])
