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

"""Interaction networks, as a graph and as a page you can look at.

An `InteractionTable` is already a network: every row is an edge between two
residues. What it is missing is a way to see it, and -- for a trajectory -- a way to
say how much of the run each contact survived.

This module adds both, and nothing else. It does not touch the analysis: it reads
tables that have already been produced.

    import interfacea as ia
    from interfacea.network import InteractionNetwork

    analyzer = ia.InteractionAnalyzer(ia.read("complex.pdb"))
    analyzer.get_hbonds(strict=True)
    analyzer.get_hydrophobic()
    analyzer.get_ionic()

    InteractionNetwork.from_table(analyzer.itable).to_html("network.html")

For a trajectory, hand it one table per frame and every edge carries the fraction of
frames it was present in:

    InteractionNetwork.from_tables(tables).to_html("network.html")

or read DynaPIN's own per-frame output, which is the same thing on disk:

    InteractionNetwork.from_csv("int_pairwise_trajectory.csv").to_html("network.html")

Two of these can be compared -- which contacts a mutant gained or lost, and how far
the rest moved -- with `interfacea.compare`, which draws its answer through this same
page.

The page is a single self-contained file: no CDN, no network access, no JavaScript
library. It opens in a browser, and `_repr_html_` puts it inline in a notebook or in
Colab.

Only `networkx` is needed, which interfacea already depends on. `pandas` is used when
reading a table or a CSV, which also comes with interfacea.
"""

import json
import logging
import math
import os

import networkx as nx

logging.getLogger(__name__).addHandler(logging.NullHandler())


# The columns interfacea's InteractionTable uses. DynaPIN rewrites some of them on
# the way to its CSV, so the readers below accept either spelling.
_PAIR_COLUMNS = ("chain_a", "chain_b", "resname_a", "resname_b", "resid_a", "resid_b")

# How much vertical room one residue label needs in a column, in pixels.
_LABEL_PITCH = 18

# And how much horizontal room, so that a label leaning outwards from the outermost
# node still lands inside the drawing instead of being cut off at its edge.
_LABEL_ROOM = 70

# The header, the controls and the footnote that sit around the drawing: measured,
# not guessed. Only the notebook iframe needs it -- a page in a browser is as tall as
# it needs to be. It is rounded up, because the drawing is inset from the page's edge
# and so always a little shorter than the height asked for: erring this way leaves a
# strip of white under the figure, erring the other way puts a scrollbar on it.
_PAGE_CHROME = 260


class InteractionNetworkError(Exception):
    pass


def _residue_key(chain, resname, resid):
    return "%s:%s%s" % (chain, resname, resid)


def _split_residue_label(label):
    """Turn DynaPIN's 'ARG166' back into ('ARG', '166').

    The name is the leading run of letters and the id is whatever follows, so an
    insertion code ('ASP581A') stays with the id instead of being read as part of
    the residue name.
    """

    cut = 0
    while cut < len(label) and label[cut].isalpha():
        cut += 1
    return label[:cut], label[cut:]


class InteractionNetwork(object):
    """Residues as nodes, interactions as edges, persistence as edge weight.

    Build one with `from_table`, `from_tables` or `from_csv` rather than directly.

    Attributes:
        graph (:obj:`networkx.Graph`): the network. Nodes carry `chain`, `resname`,
            `resid` and `label`; edges carry `frames` (how many frames held this
            contact, per interaction type), `persistence` (the same as a fraction of
            all frames) and `types`.
        frames (int): how many frames went into it. 1 for a single structure.
        name (str): what to call it on the page.
    """

    def __init__(self, graph, frames=1, name=None, per_frame=None,
                 vocabulary=None, type_style=None):
        self.graph = graph
        self.frames = max(1, int(frames))
        self.name = name or "Interaction network"
        # The frames themselves, kept so that the network can be resampled later --
        # `interfacea.compare.split_half_floor` needs to rebuild it from half of
        # them, and the graph has already averaged them away. None for a network
        # built before this existed, or handed a graph directly.
        self.per_frame = per_frame
        # Overrides for the page's wording and for how interaction types are
        # coloured and named. Left alone for an ordinary network; the difference
        # network uses them to say "change" where this one says "persistence".
        self.vocabulary = vocabulary
        self.type_style = type_style

    # ------------------------------------------------------------------ builders

    @classmethod
    def from_table(cls, table, name=None, interchain_only=False):
        """One structure, or one frame.

        Arguments:
            table: an `InteractionTable`, or the `pandas.DataFrame` inside one.
        """

        return cls.from_tables([table], name=name, interchain_only=interchain_only)

    @classmethod
    def from_tables(cls, tables, name=None, interchain_only=False):
        """Several frames of the same complex.

        An edge's persistence is the fraction of the frames given here that held it,
        so handing in every frame of a trajectory gives the number people mean by
        persistence. Handing in a subset gives the persistence over that subset.
        """

        frames = [cls._as_dataframe(t) for t in tables]
        if not frames:
            raise InteractionNetworkError("no tables to build a network from")

        contacts = [cls._contacts_in_frame(frame, interchain_only) for frame in frames]
        return cls(cls._build_graph(contacts), frames=len(frames), name=name,
                   per_frame=contacts)

    @classmethod
    def from_csv(cls, path, name=None, interchain_only=False, frame_column="Frame"):
        """A per-frame table on disk, such as DynaPIN's int_pairwise_trajectory.csv.

        A `Frame` column splits the rows into frames. Without one the whole file is
        read as a single structure.
        """

        import pandas as pd

        table = pd.read_csv(path)
        name = name or os.path.basename(path)

        column = next((c for c in table.columns if c.lower() == frame_column.lower()),
                      None)
        if column is None:
            return cls.from_table(table, name=name, interchain_only=interchain_only)

        # sort_values keeps the frames in trajectory order; groupby alone would sort
        # them as strings if the column ever came in as text.
        groups = [group for _, group in table.groupby(column, sort=True)]
        return cls.from_tables(groups, name=name, interchain_only=interchain_only)

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _as_dataframe(table):
        """Accept an InteractionTable or the DataFrame inside it."""

        inner = getattr(table, "_table", None)
        return table if inner is None else inner

    @staticmethod
    def _row_pairs(frame):
        """Yield (side_a, side_b, itype) per row, whichever column spelling is used.

        Each side is (chain, resname, resid). interfacea writes resname and resid in
        their own columns; DynaPIN merges them into residue_a / residue_b on its way
        to CSV, so both are read here rather than asking the caller to normalise.
        """

        columns = set(frame.columns)
        merged = {"residue_a", "residue_b"} <= columns
        if not merged and not {"resname_a", "resid_a"} <= columns:
            raise InteractionNetworkError(
                "table has neither resname_a/resid_a nor residue_a; columns are %s"
                % sorted(columns)
            )
        if not {"chain_a", "chain_b", "itype"} <= columns:
            raise InteractionNetworkError(
                "table is missing chain_a, chain_b or itype; columns are %s"
                % sorted(columns)
            )

        for row in frame.itertuples(index=False):
            values = row._asdict()
            if merged:
                name_a, id_a = _split_residue_label(str(values["residue_a"]))
                name_b, id_b = _split_residue_label(str(values["residue_b"]))
            else:
                name_a, id_a = str(values["resname_a"]), str(values["resid_a"])
                name_b, id_b = str(values["resname_b"]), str(values["resid_b"])

            yield ((str(values["chain_a"]), name_a, id_a),
                   (str(values["chain_b"]), name_b, id_b),
                   str(values["itype"]))

    @classmethod
    def _contacts_in_frame(cls, frame, interchain_only):
        """What this frame holds, as a set.

        A set, because one frame can list the same residue pair several times -- once
        per atom pair -- and a contact a residue pair makes twice in a frame is still
        one frame of persistence.
        """

        contacts = set()
        residues = {}
        for side_a, side_b, itype in cls._row_pairs(frame):
            if interchain_only and side_a[0] == side_b[0]:
                continue

            key_a = _residue_key(*side_a)
            key_b = _residue_key(*side_b)
            if key_a == key_b:
                continue  # a residue interacting with itself is not an edge

            residues[key_a] = side_a
            residues[key_b] = side_b
            # Sorted, so that a pair written one way round in one frame and the other
            # way round in the next is still the same edge.
            pair = tuple(sorted((key_a, key_b)))
            contacts.add((pair, itype))

        return contacts, residues

    @classmethod
    def _build_graph(cls, per_frame):
        graph = nx.Graph()

        for contacts, residues in per_frame:
            for key, (chain, resname, resid) in residues.items():
                if key not in graph:
                    graph.add_node(key, chain=chain, resname=resname, resid=resid,
                                   label="%s%s" % (resname, resid))

            for (key_a, key_b), itype in contacts:
                if graph.has_edge(key_a, key_b):
                    counts = graph[key_a][key_b]["frames"]
                else:
                    graph.add_edge(key_a, key_b, frames={})
                    counts = graph[key_a][key_b]["frames"]
                counts[itype] = counts.get(itype, 0) + 1

        total = len(per_frame)
        for _, _, data in graph.edges(data=True):
            counts = data["frames"]
            data["types"] = sorted(counts)
            data["persistence"] = {t: n / total for t, n in counts.items()}
            # The edge as a whole is as persistent as its most persistent type: the
            # contact existed in that fraction of frames, whatever held it together.
            data["weight"] = max(data["persistence"].values())

        return graph

    # -------------------------------------------------------------------- layouts

    def _layout(self, how, width, height, margin):
        """Pixel coordinates per node.

        'bipartite' puts each chain in its own column, residues ordered by number --
        far easier to read for a two-chain interface than any force layout, and the
        ordering carries real information. 'spring' is networkx's force layout with a
        fixed seed, so the same network always draws the same way. 'auto' takes the
        first when there are exactly two chains and the second otherwise.
        """

        chains = sorted({data["chain"] for _, data in self.graph.nodes(data=True)})
        if how == "auto":
            how = "bipartite" if len(chains) == 2 else "spring"

        if how == "bipartite":
            return self._columns_layout(chains, width, height, margin), how
        if how == "spring":
            return self._spring_layout(width, height, margin), how
        raise InteractionNetworkError("unknown layout %r" % how)

    def _columns_layout(self, chains, width, height, margin):
        positions = {}
        columns = len(chains)
        # The outer columns are inset by a label's width: their labels lean outwards.
        side = margin + _LABEL_ROOM
        span = (width - 2 * side) / max(1, columns - 1) if columns > 1 else 0

        for index, chain in enumerate(chains):
            members = [key for key, data in self.graph.nodes(data=True)
                       if data["chain"] == chain]
            # By residue number, so that the column reads along the sequence. The key
            # is a fallback for ids that are not plain integers (insertion codes).
            members.sort(key=lambda k: (_as_int(self.graph.nodes[k]["resid"]), k))

            x = side + index * span
            if len(members) == 1:
                positions[members[0]] = (x, height / 2.0)
                continue
            step = (height - 2 * margin) / (len(members) - 1)
            for row, key in enumerate(members):
                positions[key] = (x, margin + row * step)

        return positions

    def _spring_layout(self, width, height, margin):
        # seed fixed: a figure that moves every time it is redrawn is not a figure.
        raw = nx.spring_layout(self.graph, seed=0, weight="weight")
        xs = [p[0] for p in raw.values()] or [0.0]
        ys = [p[1] for p in raw.values()] or [0.0]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        def rescale(value, low, high, size, inset):
            if high - low < 1e-9:
                return size / 2.0
            return inset + (value - low) / (high - low) * (size - 2 * inset)

        # Wider inset across, for the same reason the columns are inset: labels.
        return {key: (rescale(p[0], x_min, x_max, width, margin + _LABEL_ROOM),
                      rescale(p[1], y_min, y_max, height, margin))
                for key, p in raw.items()}

    # ----------------------------------------------------------------- rendering

    def compare(self, other, labels=("A", "B"), match_on="position",
                chain_map=None):
        """What changed between this network and another one.

        See `interfacea.compare.NetworkComparison`. Imported here rather than at the
        top of the file, because that module imports this one.
        """

        from .compare import NetworkComparison

        return NetworkComparison(self, other, labels=labels, match_on=match_on,
                                 chain_map=chain_map)

    def to_graph(self):
        """The networkx graph, for anyone who would rather do their own thing."""

        return self.graph

    def to_html(self, path=None, layout="auto", width=900, height=700,
                min_persistence=0.0):
        """Write the page, and return it as a string.

        Arguments:
            path: where to write it. None returns the HTML without writing.
            layout: 'auto', 'bipartite' or 'spring'.
            min_persistence: where the page's slider starts. The data is always
                written in full, so the slider can still be dragged back down.
        """

        document = self._render(layout, width, height, min_persistence)
        if path is not None:
            with open(path, "w") as handle:
                handle.write(document)
            logging.info("wrote interaction network to %s", path)
        return document

    def _repr_html_(self):
        """Draw inline in a notebook or in Colab.

        The page goes into an iframe rather than straight into the notebook's own
        document, for two reasons. A notebook inserts HTML output by assigning
        `innerHTML`, which never runs a `<script>`, so dropped in directly the page
        would be a drawing that does nothing. And the page styles `body` and `*`,
        which belong to the notebook once the two share a document. `srcdoc` gives
        it the document it was written for, and keeps it to itself.

        The iframe is capped at the drawing's own width so the drawing is never
        scaled up past the height reserved for it; a narrower output area shrinks it
        and leaves a little slack underneath, which is the harmless way to be wrong.
        """

        width, height = 900, 700
        _, _, height = self._resolve("auto", height)
        return (
            '<iframe srcdoc="%s" title="%s" sandbox="allow-scripts" '
            'style="width: 100%%; max-width: %dpx; height: %dpx; border: 1px solid '
            '#e3e6ea; border-radius: 8px;"></iframe>'
        ) % (_escape(self._render("auto", width, height, 0.0)),
             _escape(self.name), width, height + _PAGE_CHROME)

    def _resolve(self, layout, height, margin=60):
        """Pick the layout, and the canvas height the drawing actually needs.

        Returns the chains, the layout chosen and the height, so that anything
        sizing a box around the drawing agrees with the drawing itself.
        """

        chains = sorted({data["chain"] for _, data in self.graph.nodes(data=True)})
        used = "bipartite" if (layout == "auto" and len(chains) == 2) else layout
        if used == "auto":
            used = "spring"

        if used == "bipartite":
            # `height` is a floor, not a ceiling: a column of eighty residues needs
            # room for eighty labels, and squeezing them into the default would
            # stack them on top of each other.
            tallest = max([sum(1 for _, d in self.graph.nodes(data=True)
                               if d["chain"] == chain) for chain in chains] or [1])
            height = max(height, 2 * margin + (tallest - 1) * _LABEL_PITCH)

        return chains, used, height

    def _payload(self, layout, width, height):
        margin = 60
        chains, used, height = self._resolve(layout, height, margin)

        positions, _ = self._layout(used, width, height, margin)
        degrees = dict(self.graph.degree())
        busiest = max(degrees.values()) if degrees else 1

        nodes = []
        for key, data in self.graph.nodes(data=True):
            x, y = positions[key]
            nodes.append({
                "id": key,
                "label": data["label"],
                "chain": data["chain"],
                "resname": data["resname"],
                "resid": data["resid"],
                "degree": degrees.get(key, 0),
                # Area with degree rather than radius, so a busy residue does not
                # swamp the picture.
                "r": 5.0 + 6.0 * math.sqrt(degrees.get(key, 0) / float(busiest or 1)),
                "x": round(x, 2),
                "y": round(y, 2),
            })

        edges = []
        for key_a, key_b, data in self.graph.edges(data=True):
            edges.append({
                "source": key_a,
                "target": key_b,
                "weight": round(data["weight"], 4),
                "types": data["types"],
                "persistence": {t: round(v, 4)
                                for t, v in sorted(data["persistence"].items())},
                # Only the difference network sets one: a line of its own for the
                # tooltip, where a bare percentage would not say enough.
                "note": data.get("note", ""),
            })
        # Thin edges first, so a persistent contact is never hidden under a rare one.
        edges.sort(key=lambda e: e["weight"])

        types = sorted({t for e in edges for t in e["types"]})
        return {
            "name": self.name,
            "frames": self.frames,
            "chains": chains,
            "types": types,
            "nodes": nodes,
            "edges": edges,
            "width": width,
            "height": height,
            "layout": used,
            "vocabulary": self.vocabulary or {},
            "typeStyle": self.type_style or {},
        }

    def _render(self, layout, width, height, min_persistence):
        payload = self._payload(layout, width, height)
        payload["minPersistence"] = float(min_persistence)

        # '</' is escaped so that nothing in the data can close the script element.
        data = json.dumps(payload, sort_keys=True).replace("</", "<\\/")
        return (_TEMPLATE
                .replace("__TITLE__", _escape(self.name))
                .replace("__DATA__", data))


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _escape(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


# The page. One file, no CDN and no library: it has to open on a cluster node with no
# network, and it has to still open in five years.
#
# The palette started as DynaPIN's own -- its IBM colour-blind-safe chain colours,
# split between the chains and the interaction types -- and was then chosen again for
# how it looks, because that set is built for warning lights rather than for a figure.
# Nearly every edge in a drawing is hydrophobic, so that one colour is most of the ink
# on the page: at IBM's grass green and beside a hot magenta the whole thing read like
# a highlighter. What is here now says the same things in a quieter register.
#
# Hydrophobic takes a deep teal, the calm colour the drawing is mostly made of. Ionic
# is rare and worth noticing, so it keeps a warm red. Hydrogen bonds take the violet,
# which nothing else is near. The chains are a blue and an amber -- the oldest legible
# pair there is for two things that face each other -- and a third chain, if there is
# one, takes a deep raspberry.
#
# Quieter does not mean greyer. Desaturating these was tried first and fails the
# method outright: muted greens and teals drop under the chroma floor and collapse to
# the same colour under deuteranopia. The calm comes from the choice of hue and from
# lightness, with chroma left where it has to be.
#
# Each trio was validated on its own against a white surface, all pairs: the types at
# worst deltaE 10.8 under deuteranopia with every one over 3:1 contrast, the chains at
# worst 20.9, with the amber just under 3:1. The one pair the two trios share a page
# with -- a blue node against a teal edge -- is closer than either trio's own worst,
# and is carried by the thing the method asks for in exchange: a node is a filled disc
# with its residue written beside it, an edge is a thin line with a dash pattern of its
# own. Neither chain nor interaction type is ever colour alone. Persistence is stroke
# width and opacity.
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --surface: #ffffff;
    --panel: #f6f7f9;
    --border: #e3e6ea;
    --ink: #1f2328;
    --muted: #6b7280;
    --edge: #52606d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--surface);
    color: var(--ink);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
          "Helvetica Neue", Arial, sans-serif;
  }
  .wrap { padding: 20px 22px 26px; }
  h1 { font-size: 17px; font-weight: 600; margin: 0 0 2px; }
  .sub { color: var(--muted); font-size: 13px; margin: 0 0 16px; }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 18px;
    padding: 12px 14px; margin-bottom: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
  }
  .controls label { display: inline-flex; align-items: center; gap: 7px; cursor: pointer; }
  .controls .group { display: flex; align-items: center; gap: 14px; }
  .controls .spacer { flex: 1 1 auto; }
  input[type=range] { width: 180px; vertical-align: middle; }
  button {
    font: inherit; padding: 4px 11px; border-radius: 6px; cursor: pointer;
    border: 1px solid var(--border); background: #fff; color: var(--ink);
  }
  button:hover { background: var(--panel); }
  .figure { border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  /* height follows the viewBox aspect ratio: a fixed height would leave the
     drawing floating in a band of white as soon as the window is narrow. */
  svg { display: block; width: 100%; height: auto; background: var(--surface);
        cursor: grab; }
  svg.panning { cursor: grabbing; }
  .legend {
    display: flex; flex-wrap: wrap; gap: 22px;
    margin-top: 14px; font-size: 13px; color: var(--muted);
  }
  .legend .item { display: inline-flex; align-items: center; gap: 7px; }
  .legend .swatch { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
  .chip { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
  .tip {
    position: fixed; pointer-events: none; opacity: 0; transition: opacity .08s;
    background: #1f2328; color: #fff; padding: 8px 10px; border-radius: 6px;
    font-size: 12.5px; line-height: 1.45; max-width: 280px; z-index: 10;
    box-shadow: 0 4px 14px rgba(0,0,0,.18);
  }
  .tip b { font-weight: 600; }
  .tip .row { color: #d6dae0; }
  .count { font-variant-numeric: tabular-nums; }
  .hint { color: var(--muted); font-size: 12.5px; }
  .empty { padding: 40px; text-align: center; color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <h1 id="title"></h1>
  <p class="sub" id="subtitle"></p>

  <div class="controls">
    <div class="group" id="typeToggles"></div>
    <div class="group">
      <label for="slider" id="sliderLabel">Minimum persistence</label>
      <input type="range" id="slider" min="0" max="100" step="1" value="0">
      <span class="count" id="sliderValue">0%</span>
    </div>
    <div class="spacer"></div>
    <span class="count" id="tally"></span>
    <span class="hint" id="hint"></span>
    <button id="reset" type="button">Reset view</button>
  </div>

  <div class="figure">
    <svg id="canvas"></svg>
  </div>

  <div class="legend" id="legend"></div>
</div>
<div class="tip" id="tip"></div>

<script>
"use strict";
var DATA = __DATA__;
/* Wording and type styling the builder wanted changed. Everything below asks these
   first and falls back to what an ordinary persistence network says, so one page
   serves both it and the difference network without either knowing about the other. */
var VOCAB = DATA.vocabulary || {};
var STYLE = DATA.typeStyle || {};

var SVG_NS = "http://www.w3.org/2000/svg";

/* Chains: blue, amber, raspberry. Worst all-pairs deltaE 20.9 under deuteranopia; the
   amber sits just under 3:1 against white, which the residue label beside every node
   covers. Chains past the third fall back to grey rather than inventing a hue. */
var CHAIN_COLOURS = ["#257de0", "#E08A1E", "#A8185B"];
var CHAIN_FALLBACK = "#8A8F98";

/* Interaction type, by name rather than by position, so that a run with no ionic
   contacts does not hand the ionic colour to something else. Checked as a trio:
   worst all-pairs deltaE 10.8 under deuteranopia, every one of them over 3:1
   against white. The dash pattern repeats the same distinction, so type survives being
   printed in grey. */
var TYPE_COLOURS = {
  hbond: "#7048E8",
  hydrophobic: "#0E9488",
  ionic: "#E0484F"
};
var TYPE_DASHES = {
  hbond: "",
  hydrophobic: "2 4",
  ionic: "7 4"
};
/* Only reached if interfacea ever grows a fourth interaction type. Validated as its
   own trio, and kept off the six hues above. */
var SPARE_COLOURS = ["#2F7D32", "#B5349B", "#1F77C8"];
var SPARE_DASHES = ["10 3 2 3", "1 3", "5 2 1 2"];

var TYPE_NAMES = {
  hbond: "hydrogen bond",
  hydrophobic: "hydrophobic",
  ionic: "ionic"
};

function colourOf(chain) {
  /* A figure where the edges are the subject says so by spending no colour on the
     nodes: the difference network sets this, and chain identity is carried by the
     column a node sits in and by the label beside it. */
  if (VOCAB.nodeColour) { return VOCAB.nodeColour; }
  var index = DATA.chains.indexOf(chain);
  return index >= 0 && index < CHAIN_COLOURS.length
    ? CHAIN_COLOURS[index] : CHAIN_FALLBACK;
}
/* A type this build does not know about -- someone adding an analysis -- still gets
   a colour and a pattern of its own rather than falling in with a known one. */
function spareIndex(type) {
  var unknown = DATA.types.filter(function (t) { return !TYPE_COLOURS[t]; });
  return unknown.indexOf(type);
}
function dashOf(type) {
  if (STYLE[type] && STYLE[type].dash !== undefined) { return STYLE[type].dash; }
  if (TYPE_DASHES[type] !== undefined) { return TYPE_DASHES[type]; }
  var index = spareIndex(type);
  return SPARE_DASHES[(index < 0 ? 0 : index) % SPARE_DASHES.length];
}
function colourOfType(type) {
  if (STYLE[type] && STYLE[type].colour) { return STYLE[type].colour; }
  if (TYPE_COLOURS[type]) { return TYPE_COLOURS[type]; }
  var index = spareIndex(type);
  return SPARE_COLOURS[(index < 0 ? 0 : index) % SPARE_COLOURS.length];
}
function nameOf(type) {
  if (STYLE[type] && STYLE[type].name) { return STYLE[type].name; }
  return TYPE_NAMES[type] || type;
}
function percent(value) { return Math.round(value * 100) + "%"; }

function el(tag, attrs) {
  var node = document.createElementNS(SVG_NS, tag);
  for (var key in attrs) { node.setAttribute(key, attrs[key]); }
  return node;
}

/* ---------------------------------------------------------------- build the scene */

var svg = document.getElementById("canvas");
svg.setAttribute("viewBox", "0 0 " + DATA.width + " " + DATA.height);
/* width and height are set in CSS; these are the fallback for anything that reads
   the attributes instead, and they keep the aspect ratio the viewBox asks for. */
svg.setAttribute("width", DATA.width);
svg.setAttribute("height", DATA.height);

var scene = el("g", {});
svg.appendChild(scene);

var byId = {};
DATA.nodes.forEach(function (node) { byId[node.id] = node; });

var edgeLayer = el("g", {fill: "none", "stroke-linecap": "round"});
var nodeLayer = el("g", {});
scene.appendChild(edgeLayer);
scene.appendChild(nodeLayer);

/* One path per (edge, type): an edge held by both a hydrogen bond and an ionic
   contact has to show both patterns, and each has its own persistence. Parallel
   types are nudged apart so neither hides the other. */
var drawnEdges = [];
DATA.edges.forEach(function (edge) {
  var a = byId[edge.source], b = byId[edge.target];
  if (!a || !b) { return; }
  var types = edge.types;
  types.forEach(function (type, index) {
    var strength = edge.persistence[type];
    var offset = (index - (types.length - 1) / 2) * 3.0;
    var dx = b.x - a.x, dy = b.y - a.y;
    var length = Math.sqrt(dx * dx + dy * dy) || 1;
    var nx = -dy / length * offset, ny = dx / length * offset;

    var path = el("line", {
      x1: a.x + nx, y1: a.y + ny, x2: b.x + nx, y2: b.y + ny,
      stroke: colourOfType(type),
      "stroke-width": (1 + 4 * strength).toFixed(2),
      "stroke-dasharray": dashOf(type),
      "stroke-opacity": (0.45 + 0.45 * strength).toFixed(3)
    });
    edgeLayer.appendChild(path);
    drawnEdges.push({el: path, edge: edge, type: type, strength: strength,
                     a: a.id, b: b.id, baseOpacity: 0.45 + 0.45 * strength});
  });
});

var drawnNodes = DATA.nodes.map(function (node) {
  var group = el("g", {});
  var circle = el("circle", {
    cx: node.x, cy: node.y, r: node.r,
    fill: colourOf(node.chain), stroke: "#ffffff", "stroke-width": "1.5"
  });
  /* The label sits outside the node and leans away from the middle of its own
     column, so two columns of labels never grow into each other. */
  var toLeft = node.x < DATA.width / 2;
  var text = el("text", {
    x: node.x + (toLeft ? -(node.r + 6) : (node.r + 6)),
    y: node.y + 4,
    "text-anchor": toLeft ? "end" : "start",
    fill: "var(--ink)", "font-size": "11.5",
    "font-family": "inherit"
  });
  text.textContent = node.label;
  group.appendChild(circle);
  group.appendChild(text);
  nodeLayer.appendChild(group);
  return {el: group, circle: circle, text: text, node: node};
});

/* --------------------------------------------------------------------- filtering */

var activeTypes = {};
DATA.types.forEach(function (type) { activeTypes[type] = true; });
var threshold = DATA.minPersistence || 0;

function apply() {
  var liveNodes = {};
  /* Counted as contacts between residues, which is what the header counts too. One
     residue pair held by both a hydrogen bond and an ionic contact draws two lines
     but is still one contact. */
  var liveEdges = {};

  drawnEdges.forEach(function (item) {
    var visible = activeTypes[item.type] && item.strength >= threshold - 1e-9;
    item.visible = visible;
    item.el.style.display = visible ? "" : "none";
    if (visible) {
      liveEdges[item.a + "|" + item.b] = true;
      liveNodes[item.a] = true;
      liveNodes[item.b] = true;
    }
  });

  var shown = Object.keys(liveEdges).length;

  var residues = 0;
  drawnNodes.forEach(function (item) {
    var live = !!liveNodes[item.node.id];
    if (live) { residues += 1; }
    /* Residues with nothing left to show are dimmed rather than removed, so the
       layout stays put while the slider moves and the eye can follow it. */
    item.el.style.opacity = live ? "1" : "0.15";
  });

  document.getElementById("tally").textContent =
    shown + " contact" + (shown === 1 ? "" : "s") +
    " · " + residues + " residue" + (residues === 1 ? "" : "s") + " shown";
}

/* ------------------------------------------------------------------- highlighting */

var pinned = null;

function highlight(id) {
  if (id === null) {
    drawnEdges.forEach(function (item) {
      item.el.setAttribute("stroke-opacity", item.baseOpacity.toFixed(3));
    });
    drawnNodes.forEach(function (item) { item.circle.setAttribute("stroke", "#ffffff"); });
    apply();
    return;
  }

  /* Selecting fades the rest rather than recolouring the selection: the edge colour
     is carrying the interaction type and must not be spent on highlighting too. */
  drawnEdges.forEach(function (item) {
    var touches = item.a === id || item.b === id;
    item.el.setAttribute("stroke-opacity", touches ? "1" : "0.07");
  });
  drawnNodes.forEach(function (item) {
    var near = item.node.id === id || drawnEdges.some(function (e) {
      return e.visible && ((e.a === id && e.b === item.node.id) ||
                           (e.b === id && e.a === item.node.id));
    });
    item.el.style.opacity = near ? "1" : "0.2";
    item.circle.setAttribute("stroke", item.node.id === id ? "#1f2328" : "#ffffff");
  });
}

var tip = document.getElementById("tip");

function partnersOf(id) {
  var rows = [];
  drawnEdges.forEach(function (item) {
    if (!item.visible) { return; }
    var other = item.a === id ? item.b : (item.b === id ? item.a : null);
    if (other === null) { return; }
    rows.push({label: byId[other].label + " (" + byId[other].chain + ")",
               type: item.type, strength: item.strength,
               note: item.edge.note || ""});
  });
  rows.sort(function (p, q) { return q.strength - p.strength; });
  return rows;
}

function showTip(event, node) {
  var rows = partnersOf(node.id);
  var html = "<b>" + node.resname + " " + node.resid + "</b> · chain " + node.chain;
  var scope = VOCAB.scope ||
    (DATA.frames > 1 ? "over " + DATA.frames + " frames" : "");
  if (scope) {
    html += "<br><span class='row'>" + scope + "</span>";
  }
  if (rows.length) {
    html += "<br><span class='row'>";
    rows.slice(0, 8).forEach(function (row) {
      html += "<br>" + row.label + " — " + nameOf(row.type);
      if (row.note) { html += ": " + row.note; }
      else if (DATA.frames > 1) { html += " " + percent(row.strength); }
    });
    if (rows.length > 8) { html += "<br>… and " + (rows.length - 8) + " more"; }
    html += "</span>";
  } else {
    html += "<br><span class='row'>nothing shown at this filter</span>";
  }
  tip.innerHTML = html;
  tip.style.opacity = "1";
  moveTip(event);
}

function moveTip(event) {
  var pad = 14;
  var box = tip.getBoundingClientRect();
  var x = event.clientX + pad;
  var y = event.clientY + pad;
  if (x + box.width > window.innerWidth) { x = event.clientX - box.width - pad; }
  if (y + box.height > window.innerHeight) { y = event.clientY - box.height - pad; }
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}

function hideTip() { tip.style.opacity = "0"; }

drawnNodes.forEach(function (item) {
  item.el.style.cursor = "pointer";
  item.el.addEventListener("mouseenter", function (event) {
    if (pinned === null) { highlight(item.node.id); }
    showTip(event, item.node);
  });
  item.el.addEventListener("mousemove", moveTip);
  item.el.addEventListener("mouseleave", function () {
    if (pinned === null) { highlight(null); }
    hideTip();
  });
  item.el.addEventListener("click", function (event) {
    event.stopPropagation();
    pinned = pinned === item.node.id ? null : item.node.id;
    highlight(pinned);
  });
});

svg.addEventListener("click", function () { pinned = null; highlight(null); });

/* ------------------------------------------------------------------ pan and zoom */

var view = {x: 0, y: 0, k: 1};
function applyView() {
  scene.setAttribute("transform",
    "translate(" + view.x + "," + view.y + ") scale(" + view.k + ")");
}

svg.addEventListener("wheel", function (event) {
  /* Plain wheel belongs to the page: a figure that swallows the scroll is a figure
     you cannot scroll past, which in a notebook means a figure you cannot get away
     from. Zoom asks for the modifier, the way a map does. */
  if (!event.ctrlKey && !event.metaKey) { return; }
  event.preventDefault();
  var rect = svg.getBoundingClientRect();
  var scale = DATA.width / rect.width;
  var px = (event.clientX - rect.left) * scale;
  var py = (event.clientY - rect.top) * scale;
  var factor = Math.exp(-event.deltaY * 0.0015);
  var next = Math.min(8, Math.max(0.3, view.k * factor));
  /* Zoom about the pointer: the point under the cursor must not move. */
  view.x = px - (px - view.x) * (next / view.k);
  view.y = py - (py - view.y) * (next / view.k);
  view.k = next;
  applyView();
}, {passive: false});

var dragging = null;
svg.addEventListener("mousedown", function (event) {
  dragging = {x: event.clientX, y: event.clientY, vx: view.x, vy: view.y};
  svg.classList.add("panning");
});
window.addEventListener("mousemove", function (event) {
  if (!dragging) { return; }
  var rect = svg.getBoundingClientRect();
  var scale = DATA.width / rect.width;
  view.x = dragging.vx + (event.clientX - dragging.x) * scale;
  view.y = dragging.vy + (event.clientY - dragging.y) * scale;
  applyView();
});
window.addEventListener("mouseup", function () {
  dragging = null;
  svg.classList.remove("panning");
});

document.getElementById("reset").addEventListener("click", function () {
  view = {x: 0, y: 0, k: 1};
  applyView();
  pinned = null;
  highlight(null);
});

/* --------------------------------------------------------------------- the chrome */

document.getElementById("title").textContent = DATA.name;
document.getElementById("subtitle").textContent =
  (VOCAB.subtitle ||
    DATA.nodes.length + " residues, " + DATA.edges.length + " contacts across " +
    DATA.chains.length + " chain" + (DATA.chains.length === 1 ? "" : "s") +
    (DATA.frames > 1 ? ", over " + DATA.frames + " frames" : ", single structure")) +
  " · " + DATA.layout + " layout";

var toggles = document.getElementById("typeToggles");
DATA.types.forEach(function (type) {
  var label = document.createElement("label");
  var box = document.createElement("input");
  box.type = "checkbox";
  box.checked = true;
  box.addEventListener("change", function () {
    activeTypes[type] = box.checked;
    highlight(pinned);
  });
  /* The switch carries the colour it switches, so the mapping is readable without
     looking down at the legend. */
  var chip = document.createElement("span");
  chip.className = "chip";
  chip.style.background = colourOfType(type);
  label.appendChild(box);
  label.appendChild(chip);
  label.appendChild(document.createTextNode(nameOf(type)));
  toggles.appendChild(label);
});

var slider = document.getElementById("slider");
var sliderValue = document.getElementById("sliderValue");
slider.value = Math.round(threshold * 100);
sliderValue.textContent = slider.value + "%";
if (VOCAB.sliderLabel) {
  document.getElementById("sliderLabel").textContent = VOCAB.sliderLabel;
}
var sliderLives = VOCAB.slider === undefined ? DATA.frames > 1 : !!VOCAB.slider;
slider.disabled = !sliderLives;
if (!sliderLives) {
  slider.title = "a single structure has nothing to average over";
}
slider.addEventListener("input", function () {
  threshold = Number(slider.value) / 100;
  sliderValue.textContent = slider.value + "%";
  highlight(pinned);
});

/* Named for the keyboard in front of the reader, not for the one this was written
   on. */
document.getElementById("hint").textContent =
  (navigator.platform || "").indexOf("Mac") === 0
    ? "drag to pan · \u2318 + scroll to zoom"
    : "drag to pan · Ctrl + scroll to zoom";

var legend = document.getElementById("legend");
/* Skipped when every node is the same colour: two identical swatches labelled with
   two different chains say less than nothing. The columns and the labels carry it. */
if (!VOCAB.nodeColour) {
  DATA.chains.forEach(function (chain) {
    var item = document.createElement("span");
    item.className = "item";
    item.innerHTML = "<span class='swatch' style='background:" + colourOf(chain) +
                     "'></span>chain " + chain;
    legend.appendChild(item);
  });
}
DATA.types.forEach(function (type) {
  var item = document.createElement("span");
  item.className = "item";
  var sample = el("svg", {width: "34", height: "10"});
  sample.appendChild(el("line", {
    x1: "0", y1: "5", x2: "34", y2: "5",
    stroke: colourOfType(type), "stroke-width": "2.5",
    "stroke-dasharray": dashOf(type)
  }));
  item.appendChild(sample);
  item.appendChild(document.createTextNode(nameOf(type)));
  legend.appendChild(item);
});
var strengthNote = VOCAB.strengthNote ||
  (DATA.frames > 1 ? "thicker line = present in more frames" : "");
if (strengthNote) {
  var note = document.createElement("span");
  note.className = "item";
  note.textContent = strengthNote;
  legend.appendChild(note);
}

if (!DATA.nodes.length) {
  document.querySelector(".figure").innerHTML =
    "<div class='empty'>No interactions to show.</div>";
}

applyView();
apply();
</script>
</body>
</html>
"""
