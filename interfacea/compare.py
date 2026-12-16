#!/usr/bin/env python

# Copyright 2026 Karaca Lab, Izmir Biomedicine and Genome Center
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Comparing two interaction networks.

Two structures, or two trajectories, of the same complex: which contacts does the
second one hold that the first did not, which did it lose, and which residues
changed how much of the interface they carry.

    from interfacea.network import InteractionNetwork

    wild = InteractionNetwork.from_csv("wt/int_pairwise_trajectory.csv")
    mutant = InteractionNetwork.from_csv("mut/int_pairwise_trajectory.csv")

    change = wild.compare(mutant, labels=("wild type", "R273H"))
    print(change.summary())
    change.edges.head(20)        # the contacts that moved most
    change.residues.head(20)     # the residues that gained or lost interface
    change.to_html("difference.html")

These graphs are *labelled* -- a node is `B/TRP/23`, not an anonymous vertex -- so
this is not graph matching, and nothing here calls for an edit distance or a graph
kernel. Those throw away the residue identities that carry the biology and mostly
recover size and density, which the contact count already gives. With stable node
identities the comparison is set algebra on edges, weighted by persistence.

Which puts the whole difficulty in "stable node identities", and in knowing how much
a network moves when nothing has happened. Both have their own section below.


Residue numbering
-----------------
interfacea reports whatever number is in the file it read. The same structure
prepared two ways can come out numbered two ways -- PDBFixer renumbering a peptide
from 1 while the deposited file numbers it from 17, say -- and then every contact
reads as changed. `compare` raises rather than report that, because a comparison
between two numberings is not a result that should be allowed to look like one.
Renumber, or align first, and compare after.

A mutation is the opposite problem: the position is the same and the residue name is
not. Matching on name and number would make one mutated residue look like one lost
and one gained. So the default is to match on chain and number alone, and the tables
carry both names, with `mutated` marking the positions where they differ.


Chain identifiers
-----------------
A docking or prediction run can hand the same two chains the opposite labels, and in
a homodimer the labelling was arbitrary to begin with. `chain_map="auto"` tries every
assignment of the second network's chains onto the first's and keeps the one with the
most contacts in common. The chosen map is on `.chain_map`, so it can be read back.


The noise floor
---------------
A Jaccard of 0.8 means nothing on its own. Two things move an interface network with
no biology behind them:

* **Cutoffs.** On 1YCR, moving only the hydrophobic cutoff by 0.2 A takes the
  interface from 19 to 30 contacts, a Jaccard of about 0.8 against itself. That one
  cannot be measured from the graphs alone -- it needs the analysis run again -- so
  run it, per system, before trusting any comparison at that scale.
* **Sampling.** A trajectory compared against itself does not score 1.0 either.
  `split_half_floor` measures that part: it splits the frames in half at random, many
  times, and compares the halves. Whatever it reports is what "nothing happened"
  looks like for that run.

Report a comparison against its floor, never on its own.
"""

import itertools
import logging
import math
import random

import networkx as nx

from .network import InteractionNetwork, InteractionNetworkError, _residue_key

logging.getLogger(__name__).addHandler(logging.NullHandler())


# What happened to a contact as a set: it is in one network, the other, or both.
# This is what the Jaccard counts, and what the tables report as `status`.
GAINED = "gained"
LOST = "lost"
KEPT = "kept"

# And which way it moved, which is a different question -- a contact that fell from
# 90% to 20% of the frames is kept, and is also most of what changed.
UP = "up"
DOWN = "down"
LEVEL = "none"

# Persistence is a count over frames, so two equal persistences subtract to exactly
# zero; the tolerance is only there to keep floating point from inventing a direction.
_LEVEL = 1e-9

# Blue for more, red for less, grey for what did not move: a diverging encoding with
# a neutral middle, not a set of categories. Blue against red is the pair that
# survives every colour vision deficiency best -- worst all-pairs deltaE 22.1 under
# protanopia, both over 3:1 against white -- and the grey sits at least 10.2 from
# either of them. The grey is below the chroma floor a categorical palette would have
# to meet, which is the point of it: it should read as absence of change.
#
# Hue carries the direction, which is the thing worth reading at a glance. The dash
# carries the other distinction -- solid means the contact crossed zero, appearing or
# disappearing outright, rather than merely moving -- and the tooltip and the tables
# carry both without colour for anyone the hue fails.
_DIFFERENCE_STYLE = {
    "gained": {"colour": "#257de0", "dash": "", "name": "gained in %s"},
    "stronger": {"colour": "#257de0", "dash": "2 4", "name": "stronger in %s"},
    "weaker": {"colour": "#E0484F", "dash": "2 4", "name": "weaker in %s"},
    "lost": {"colour": "#E0484F", "dash": "", "name": "lost in %s"},
    "unchanged": {"colour": "#8A8F98", "dash": "1 3", "name": "unchanged"},
}


def _direction(delta):
    if delta > _LEVEL:
        return UP
    if delta < -_LEVEL:
        return DOWN
    return LEVEL


def _movement(status, delta):
    """The five things the figure draws, from the two things the tables record."""

    if status == GAINED:
        return "gained"
    if status == LOST:
        return "lost"
    way = _direction(delta)
    return {UP: "stronger", DOWN: "weaker", LEVEL: "unchanged"}[way]


class NetworkComparisonError(InteractionNetworkError):
    pass


def _percent(value, frames):
    """How to write a persistence, given what it was measured over."""

    if frames > 1:
        return "%d%%" % int(round(value * 100))
    return "present" if value > 0 else "absent"


def _quantile(values, fraction):
    """The value at `fraction` of the way through a sorted list.

    Written out rather than taken from numpy: this module should not add a dependency
    for five lines of arithmetic, and interfacea does not already require it.
    """

    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _index(network, match_on, chain_map=None):
    """Both halves of what a comparison needs from one network.

    Returns (nodes, edges). `nodes` maps a position -- the thing two networks are
    matched on -- to what sits there; `edges` maps a sorted pair of positions to the
    persistence and the interaction types holding it.
    """

    graph = network.graph
    chain_map = chain_map or {}

    nodes = {}
    at_of = {}
    for key, data in graph.nodes(data=True):
        chain = chain_map.get(data["chain"], data["chain"])
        resid = str(data["resid"])
        resname = str(data["resname"])
        if match_on == "position":
            at = (chain, resid)
        elif match_on == "residue":
            at = (chain, resname, resid)
        else:
            raise NetworkComparisonError(
                "match_on must be 'position' or 'residue', not %r" % (match_on,)
            )

        if at in nodes and nodes[at]["resname"] != resname:
            # Only reachable if one network holds two residues at the same chain and
            # number, which a structure cannot -- but a badly merged table can.
            raise NetworkComparisonError(
                "chain %s number %s holds both %s and %s in %s; it cannot be matched "
                "on position" % (chain, resid, nodes[at]["resname"], resname,
                                 network.name)
            )

        nodes[at] = {"chain": chain, "resid": resid, "resname": resname,
                     "degree": graph.degree(key), "strength": 0.0}
        at_of[key] = at

    edges = {}
    for key_a, key_b, data in graph.edges(data=True):
        pair = tuple(sorted((at_of[key_a], at_of[key_b])))
        weight = float(data["weight"])
        edges[pair] = {"persistence": weight, "types": list(data["types"])}
        nodes[pair[0]]["strength"] += weight
        nodes[pair[1]]["strength"] += weight

    return nodes, edges


def _jaccard(left_edges, right_edges):
    shared = set(left_edges) & set(right_edges)
    union = set(left_edges) | set(right_edges)
    return len(shared) / float(len(union)) if union else 1.0


class NetworkComparison(object):
    """What changed between two interaction networks.

    Build one with `InteractionNetwork.compare`, or with `compare` below.

    Attributes:
        labels (tuple): what to call the two sides.
        chain_map (dict): how the second network's chains were mapped onto the
            first's. Empty unless `chain_map` was given or asked for.
        match_on (str): what a residue was matched on, 'position' or 'residue'.
        jaccard (float): shared contacts over all contacts, counting each residue
            pair once however many interactions hold it.
        weighted_jaccard (float): the same, weighted by persistence -- the sum of the
            smaller of the two persistences over the sum of the larger. For two
            single structures it is the same number as `jaccard`.
        node_overlap (float): the fraction of residues that appear in both networks.
            Anything well under 1 means the two are not describing the same residues,
            and the comparison is reading a difference in what was present at all.
    """

    def __init__(self, left, right, labels=("A", "B"), match_on="position",
                 chain_map=None, strict=True):
        if len(labels) != 2:
            raise NetworkComparisonError("labels must be a pair, got %r" % (labels,))

        self.left = left
        self.right = right
        self.labels = tuple(labels)
        self.match_on = match_on

        if chain_map == "auto":
            chain_map = _best_chain_map(left, right, match_on)
        self.chain_map = dict(chain_map or {})

        left_nodes, left_edges = _index(left, match_on)
        right_nodes, right_edges = _index(right, match_on, self.chain_map)

        shared_nodes = set(left_nodes) & set(right_nodes)
        if not shared_nodes:
            raise NetworkComparisonError(
                "%s and %s have no residue in common at all, so there is nothing to "
                "compare: %s against %s" % (
                    labels[0], labels[1],
                    _describe(left_nodes), _describe(right_nodes)))
        _check_numbering(left_nodes, right_nodes, labels, strict)

        union_nodes = set(left_nodes) | set(right_nodes)
        self.node_overlap = len(shared_nodes) / float(len(union_nodes))
        if self.node_overlap < 0.5:
            logging.warning(
                "%s and %s share only %d%% of their residues; most of what follows "
                "is a difference in which residues are there at all",
                labels[0], labels[1], int(round(100 * self.node_overlap)))

        self._left_nodes, self._left_edges = left_nodes, left_edges
        self._right_nodes, self._right_edges = right_nodes, right_edges

        self.jaccard = _jaccard(left_edges, right_edges)
        self.weighted_jaccard = self._weighted_jaccard()

        self.edge_rows = self._build_edge_rows()
        self.residue_rows = self._build_residue_rows()
        self._edges_frame = None
        self._residues_frame = None

    # --------------------------------------------------------------------- numbers

    def _weighted_jaccard(self):
        smaller = larger = 0.0
        for pair in set(self._left_edges) | set(self._right_edges):
            a = self._left_edges.get(pair, {}).get("persistence", 0.0)
            b = self._right_edges.get(pair, {}).get("persistence", 0.0)
            smaller += min(a, b)
            larger += max(a, b)
        return smaller / larger if larger else 1.0

    @staticmethod
    def _status(a, b):
        if a <= 0:
            return GAINED
        if b <= 0:
            return LOST
        return KEPT

    def _name_at(self, at):
        """The residue name at a position, and whether the two sides disagree."""

        left = self._left_nodes.get(at)
        right = self._right_nodes.get(at)
        name_a = left["resname"] if left else ""
        name_b = right["resname"] if right else ""
        mutated = bool(name_a and name_b and name_a != name_b)
        return name_a, name_b, mutated

    def _build_edge_rows(self):
        rows = []
        for pair in set(self._left_edges) | set(self._right_edges):
            left = self._left_edges.get(pair, {})
            right = self._right_edges.get(pair, {})
            a = left.get("persistence", 0.0)
            b = right.get("persistence", 0.0)

            row = {"status": self._status(a, b), "direction": _direction(b - a),
                   "persistence_a": a, "persistence_b": b, "delta": b - a,
                   "types_a": ",".join(left.get("types", [])),
                   "types_b": ",".join(right.get("types", []))}

            for side, at in zip(("a", "b"), pair):
                name_left, name_right, mutated = self._name_at(at)
                row["chain_" + side] = at[0]
                row["resid_" + side] = at[-1]
                row["resname_" + side] = name_left or name_right
                row["mutated_" + side] = mutated

            rows.append(row)

        # Biggest movers first: a gained or lost contact has the largest change there
        # is, so they rise to the top without being sorted for separately. The
        # position breaks ties, so the order is the same on every run.
        rows.sort(key=lambda r: (-abs(r["delta"]), r["chain_a"], r["resid_a"],
                                 r["chain_b"], r["resid_b"]))
        return rows

    def _build_residue_rows(self):
        rows = []
        for at in set(self._left_nodes) | set(self._right_nodes):
            left = self._left_nodes.get(at, {})
            right = self._right_nodes.get(at, {})
            name_a, name_b, mutated = self._name_at(at)
            # "strength" is the weighted degree: how much of the interface this
            # residue carries, counting a contact by how long it lasted. Degree alone
            # gives a residue with five flickering contacts the same weight as one
            # with five that never break.
            strength_a = left.get("strength", 0.0)
            strength_b = right.get("strength", 0.0)
            rows.append({
                "chain": at[0], "resid": at[-1],
                "resname_a": name_a, "resname_b": name_b, "mutated": mutated,
                "degree_a": left.get("degree", 0), "degree_b": right.get("degree", 0),
                "strength_a": strength_a, "strength_b": strength_b,
                "delta": strength_b - strength_a,
                "status": self._status(strength_a, strength_b),
                "direction": _direction(strength_b - strength_a),
            })

        rows.sort(key=lambda r: (-abs(r["delta"]), r["chain"], r["resid"]))
        return rows

    @property
    def edges(self):
        """One row per residue pair, as a `pandas.DataFrame`, biggest change first."""

        if self._edges_frame is None:
            self._edges_frame = _frame(self.edge_rows, [
                "chain_a", "resid_a", "resname_a", "chain_b", "resid_b", "resname_b",
                "status", "direction", "persistence_a", "persistence_b", "delta",
                "types_a", "types_b", "mutated_a", "mutated_b"])
        return self._edges_frame

    @property
    def residues(self):
        """One row per residue, as a `pandas.DataFrame`, biggest change first."""

        if self._residues_frame is None:
            self._residues_frame = _frame(self.residue_rows, [
                "chain", "resid", "resname_a", "resname_b", "mutated", "status",
                "direction", "degree_a", "degree_b", "strength_a", "strength_b",
                "delta"])
        return self._residues_frame

    def counts(self):
        """How many contacts were gained, lost and kept."""

        tally = {GAINED: 0, LOST: 0, KEPT: 0}
        for row in self.edge_rows:
            tally[row["status"]] += 1
        return tally

    def summary(self, floor=None):
        """A few lines saying what happened, for printing.

        Arguments:
            floor: a `NoiseFloor`, if one has been measured. Without it the Jaccard
                is printed with a reminder that it means nothing on its own.
        """

        tally = self.counts()
        mutations = [r for r in self.residue_rows if r["mutated"]]
        lines = [
            "%s vs %s" % self.labels,
            "  contacts   %d in %s, %d in %s" % (
                len(self._left_edges), self.labels[0],
                len(self._right_edges), self.labels[1]),
            "  changed    %d gained, %d lost, %d kept" % (
                tally[GAINED], tally[LOST], tally[KEPT]),
            "  jaccard    %.3f  (weighted %.3f)" % (
                self.jaccard, self.weighted_jaccard),
        ]
        if floor is None:
            lines.append("  floor      not measured -- a jaccard on its own says "
                         "nothing; see split_half_floor")
        else:
            lines.append("  floor      %.3f  (%s)" % (floor.median, floor.spread()))
            lines.append("  reading    %s" % self.against(floor))
        if self.node_overlap < 1.0:
            lines.append("  residues   %d%% of them appear in both" %
                         int(round(100 * self.node_overlap)))
        if mutations:
            lines.append("  mutated    %s" % ", ".join(
                "%s%s %s>%s" % (r["chain"], r["resid"], r["resname_a"],
                                r["resname_b"]) for r in mutations))
        if self.chain_map:
            lines.append("  chains     %s mapped as %s" % (
                self.labels[1], ", ".join("%s->%s" % kv
                                          for kv in sorted(self.chain_map.items()))))
        return "\n".join(lines)

    def against(self, floor):
        """Where this comparison's Jaccard sits relative to a measured floor."""

        low = floor.quantile(0.05)
        if self.jaccard < low:
            return ("below the floor (%.3f < %.3f) -- the two differ by more than "
                    "resampling alone does" % (self.jaccard, low))
        return ("inside the floor (%.3f >= %.3f) -- this is what the same run looks "
                "like against itself" % (self.jaccard, low))

    # --------------------------------------------------------------------- drawing

    def to_network(self, name=None):
        """The difference as an `InteractionNetwork`, so it can be drawn.

        Every edge of either network is there, coloured by what happened to it and
        drawn as thick as the change was: a contact that did not move is a hairline
        in grey, and the gained and lost ones carry the ink. A residue's label gets a
        star if the two sides disagree about its name.
        """

        graph = nx.Graph()
        frames = max(self.left.frames, self.right.frames)

        def add(at):
            name_a, name_b, mutated = self._name_at(at)
            resname = name_a or name_b
            key = _residue_key(at[0], resname, at[-1])
            if key not in graph:
                graph.add_node(key, chain=at[0], resname=resname, resid=at[-1],
                               label="%s%s%s" % (resname, at[-1],
                                                 "*" if mutated else ""))
            return key

        for row in self.edge_rows:
            at_a = (row["chain_a"], row["resid_a"])
            at_b = (row["chain_b"], row["resid_b"])
            if self.match_on == "residue":
                at_a = (row["chain_a"], row["resname_a"], row["resid_a"])
                at_b = (row["chain_b"], row["resname_b"], row["resid_b"])

            change = abs(row["delta"])
            status = _movement(row["status"], row["delta"])
            # Two single structures have nothing to put in a note that the status
            # does not already say -- "gained: absent to present". A trajectory on
            # either side does: how much of the run each side held the contact for.
            note = ""
            if frames > 1:
                note = "%s %s &rarr; %s %s" % (
                    self.labels[0],
                    _percent(row["persistence_a"], self.left.frames),
                    self.labels[1],
                    _percent(row["persistence_b"], self.right.frames))

            graph.add_edge(add(at_a), add(at_b),
                           frames={status: 1},
                           types=[status],
                           persistence={status: change},
                           weight=change,
                           note=note)

        tally = self.counts()
        chains = sorted({d["chain"] for _, d in graph.nodes(data=True)})
        vocabulary = {
            "subtitle": "%d residues, %d contacts across %d chain%s · %d gained, "
                        "%d lost, %d kept" % (
                            graph.number_of_nodes(), graph.number_of_edges(),
                            len(chains), "" if len(chains) == 1 else "s",
                            tally[GAINED], tally[LOST], tally[KEPT]),
            "sliderLabel": "Minimum change",
            "slider": True,
            "scope": "%s vs %s" % self.labels,
            "strengthNote": "thicker line = bigger change",
            # One slate for every chain. On this page the edges are the subject and
            # the chain colours would be competing with them -- the gained blue and
            # the first chain's blue are the same hue. A node keeps its identity
            # from the column it sits in and from its own label.
            "nodeColour": "#454B54",
        }
        style = {}
        for movement, look in _DIFFERENCE_STYLE.items():
            shown = look["name"]
            style[movement] = dict(look,
                                   name=shown % self.labels[1] if "%s" in shown
                                   else shown)

        return InteractionNetwork(
            graph, frames=frames,
            name=name or "%s vs %s" % self.labels,
            vocabulary=vocabulary, type_style=style)

    def to_html(self, path=None, **kwargs):
        """Write the difference network as a page. See `InteractionNetwork.to_html`."""

        return self.to_network().to_html(path, **kwargs)

    def _repr_html_(self):
        return self.to_network()._repr_html_()

    def __repr__(self):
        return "<NetworkComparison %s vs %s: jaccard %.3f>" % (
            self.labels[0], self.labels[1], self.jaccard)


def _check_numbering(left_nodes, right_nodes, labels, strict):
    """Refuse to compare two different numberings of the same complex.

    Checked per chain, not over the whole structure, because the usual way this
    happens is that one chain survived preparation with its deposited numbering and
    another was renumbered from 1. A receptor that matches residue for residue then
    hides a peptide whose every contact reads as lost and gained at once, and the
    comparison comes out looking like a result.

    A chain in only one of the two networks is a different thing -- it made no
    contacts there -- and is left to the overlap warning.
    """

    problems = []
    for chain in _chains(left_nodes) & _chains(right_nodes):
        left_ids = {at[-1] for at in left_nodes if at[0] == chain}
        right_ids = {at[-1] for at in right_nodes if at[0] == chain}
        if _looks_renumbered(left_ids, right_ids):
            problems.append("chain %s is %s in %s and %s in %s" % (
                chain, _range_of(left_ids), labels[0],
                _range_of(right_ids), labels[1]))

    if not problems:
        return

    message = ("the two networks are numbered differently: %s. Two numberings "
               "cannot be compared -- renumber or align them first, or pass "
               "strict=False if the chains really do hold different residues."
               % "; ".join(sorted(problems)))
    if strict:
        raise NetworkComparisonError(message)
    logging.warning("%s", message)


def _looks_renumbered(left_ids, right_ids):
    """Is this chain numbered two different ways, or did its contacts just move?

    Sharing no residue number at all is the symptom, but on its own it is not proof:
    a peptide that touches the receptor at one residue in one structure and at its
    neighbour in the other shares nothing either, and that is a finding rather than a
    mistake. Two things are taken as proof.

    Either the chain has enough contacting residues on both sides that missing every
    one of them cannot be a coincidence -- three is the line, which is a judgement
    and not a derivation -- or one set is the other shifted by a constant, which is
    what renumbering does and what a moving interface does not.
    """

    if left_ids & right_ids:
        return False
    if len(left_ids) >= 3 and len(right_ids) >= 3:
        return True
    if len(left_ids) >= 2 and len(left_ids) == len(right_ids):
        lefts = _as_numbers(left_ids)
        rights = _as_numbers(right_ids)
        if lefts is None or rights is None:
            return False
        return len({b - a for a, b in zip(lefts, rights)}) == 1
    return False


def _as_numbers(ids):
    """Sorted residue numbers, or None if any of them is not one."""

    try:
        return sorted(int(value) for value in ids)
    except (TypeError, ValueError):
        return None


def _describe(nodes):
    per_chain = {}
    for at in nodes:
        per_chain.setdefault(at[0], set()).add(at[-1])
    return "; ".join("chain %s %s" % (chain, _range_of(per_chain[chain]))
                     for chain in sorted(per_chain))


def _chains(nodes):
    return {at[0] for at in nodes}


def _range_of(ids):
    ordered = sorted(ids, key=lambda v: (len(v), v))
    return "%s-%s" % (ordered[0], ordered[-1]) if ordered else "empty"


def _frame(rows, columns):
    import pandas as pd

    frame = pd.DataFrame(rows, columns=columns)
    return frame.reset_index(drop=True)


def _best_chain_map(left, right, match_on):
    """Which assignment of the second network's chains onto the first's fits best.

    A docking run can label the same two chains the other way round, and in a
    homodimer there was never a right answer to begin with. Every assignment is tried
    and the one sharing the most contacts wins; a tie keeps the identity, so a pair
    that was already labelled consistently is left alone.
    """

    left_chains = sorted({d["chain"] for _, d in left.graph.nodes(data=True)})
    right_chains = sorted({d["chain"] for _, d in right.graph.nodes(data=True)})

    if len(left_chains) != len(right_chains):
        raise NetworkComparisonError(
            "cannot map chains automatically: %s has %d (%s) and %s has %d (%s)" % (
                left.name, len(left_chains), ",".join(left_chains),
                right.name, len(right_chains), ",".join(right_chains)))
    if len(right_chains) > 5:
        raise NetworkComparisonError(
            "cannot map %d chains automatically; pass chain_map yourself"
            % len(right_chains))

    _, left_edges = _index(left, match_on)
    best, best_score = {}, -1.0
    for order in itertools.permutations(left_chains):
        candidate = dict(zip(right_chains, order))
        _, right_edges = _index(right, match_on, candidate)
        score = _jaccard(left_edges, right_edges)
        # Strictly greater, so the identity map -- tried first, since both lists are
        # sorted -- survives a tie.
        if score > best_score:
            best, best_score = candidate, score

    return {k: v for k, v in best.items() if k != v}


def compare(left, right, labels=("A", "B"), match_on="position", chain_map=None,
            strict=True):
    """Compare two interaction networks. See `NetworkComparison`.

    Arguments:
        left, right: `InteractionNetwork` objects of the same complex.
        labels: what to call them, in tables, figures and messages.
        match_on: 'position' matches residues on chain and number, so a mutation is
            one residue that changed rather than one lost and one gained. 'residue'
            also requires the names to agree.
        chain_map: a dict mapping the second network's chain identifiers onto the
            first's, or 'auto' to work it out. None leaves them alone.
        strict: refuse to compare two chains that share no residue number, which is
            what two different numberings of one complex look like. False warns and
            compares anyway, for the rare case where the chains really do hold
            different residues.
    """

    return NetworkComparison(left, right, labels=labels, match_on=match_on,
                             chain_map=chain_map, strict=strict)


class NoiseFloor(object):
    """What "nothing happened" scores, for one trajectory, from resampling it.

    Attributes:
        jaccard (list): one Jaccard per replicate, half the frames against the other
            half.
        weighted_jaccard (list): the same, weighted by persistence.
        replicates (int): how many splits were taken.
        frames (int): how many frames were split.
    """

    def __init__(self, jaccard, weighted_jaccard, frames):
        self.jaccard = list(jaccard)
        self.weighted_jaccard = list(weighted_jaccard)
        self.replicates = len(self.jaccard)
        self.frames = frames

    @property
    def median(self):
        return _quantile(self.jaccard, 0.5)

    def quantile(self, fraction):
        return _quantile(self.jaccard, fraction)

    def spread(self):
        return "5-95%%: %.3f-%.3f over %d splits of %d frames" % (
            self.quantile(0.05), self.quantile(0.95), self.replicates, self.frames)

    def __repr__(self):
        return "<NoiseFloor median %.3f, %s>" % (self.median, self.spread())


def split_half_floor(network, replicates=20, seed=0, match_on="position"):
    """Compare a trajectory against itself, by splitting its frames in half.

    This is the number a real comparison has to beat. It measures one of the two
    things that move a network for no reason -- how far the sampling alone takes it.
    The other, the cutoffs, cannot be measured from a finished graph: run the
    analysis again at a slightly different cutoff to see that one.

    Arguments:
        network: an `InteractionNetwork` built from several frames.
        replicates: how many random splits to take.
        seed: fixed, so a floor quoted in a paper can be reproduced.
    """

    per_frame = getattr(network, "per_frame", None)
    if not per_frame:
        raise NetworkComparisonError(
            "%s does not keep its frames, so it cannot be resampled; build it with "
            "from_tables or from_csv" % network.name)
    if len(per_frame) < 4:
        raise NetworkComparisonError(
            "need at least 4 frames to split in half, got %d" % len(per_frame))

    rng = random.Random(seed)
    order = list(range(len(per_frame)))
    cut = len(order) // 2

    jaccard, weighted = [], []
    for _ in range(replicates):
        rng.shuffle(order)
        halves = []
        for side in (order[:cut], order[cut:]):
            frames = [per_frame[i] for i in side]
            halves.append(InteractionNetwork(
                InteractionNetwork._build_graph(frames), frames=len(frames),
                name=network.name))
        try:
            change = NetworkComparison(halves[0], halves[1],
                                       labels=("half", "half"), match_on=match_on)
        except NetworkComparisonError:
            # Two halves with nothing in common means the run has no stable contact
            # at all; that is a floor of zero, not an error.
            jaccard.append(0.0)
            weighted.append(0.0)
            continue
        jaccard.append(change.jaccard)
        weighted.append(change.weighted_jaccard)

    return NoiseFloor(jaccard, weighted, frames=len(per_frame))
