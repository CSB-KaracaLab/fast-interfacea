# fast-interfacea

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CSB-KaracaLab/fast-interfacea/blob/main/notebooks/interaction_network.ipynb)

A faster [interfacea](https://github.com/JoaoRodrigues/interfacea) that returns the
same answers.

interfacea is the library [DynaPIN](https://github.com/CSB-KaracaLab/DynaPIN) uses to
find the interactions at a protein–protein interface. On a single structure it is
quick enough that nobody minds. On a trajectory it is called once per frame, and the
cost shows: most of a run is spent rediscovering that the twenty standard amino acids
still have the shapes they had in frame 1.

This package fixes that and nothing else. The import name is still `interfacea`, so
it is a drop-in replacement: nothing that uses interfacea needs to change a line.

## How much faster

Best of three runs of the three analyses DynaPIN calls — hydrogen bonds, hydrophobic
contacts, ionic interactions — including building the `Structure`, which is what a
trajectory pays per frame. Apple M5, Python 3.10, OpenMM 8.6.

| structure | residues | baseline | this package | speed-up |
|---|---:|---:|---:|---:|
| 1YCR  |  98 | 0.329 s | 0.034 s |  9.7× |
| 2NLA  | 171 | 0.547 s | 0.050 s | 10.9× |
| 2A9K  | 377 | 1.386 s | 0.096 s | 14.4× |
| 6M0J  | 791 | 3.660 s | 0.207 s | 17.7× |

The gain grows with the structure, because the work that is saved grows with the
number of residues while the cache that saves it does not: it holds one entry per
distinct residue shape, a few hundred at most, however long the trajectory runs.

The first frame pays more than the rest, since it is the one filling the cache. Even
then it is faster than the baseline — 0.094 s to 0.267 s across the same four
structures, 3.5× to 13.7× — because the second change below does not need warming up.
Reproduce any of this with `python tests/benchmark.py` (add `--cold` for the
first-frame figures).

## What changed

Two functions, both pure performance.

**`FunctionalGroup.match()`** asks whether a residue contains a chemical group — a
carboxylate, a guanidinium — by subgraph isomorphism, which is the most expensive
thing the library does. The question is answered from the group's definition and the
residue's atoms and intra-residue bonds, and from no coordinate at all, so the answer
is a property of the two shapes. It is now memoised on exactly those two shapes. A
protein is mostly twenty amino acids repeated, so nearly every question after the
first few hundred is one already answered.

**`Structure.get_neighbors()`** turns the atom indices the k-d tree returns back into
`Atom`, `Residue` or `Chain` objects. It used to do that by walking the entire
topology on every call, and a single analysis calls it thousands of times. The walk
now happens once and the index is kept, rebuilt whenever the topology is replaced or
changes size.

Neither touches the searching or the geometry. The matching itself was moved into a
helper and otherwise left alone; the neighbour search is untouched.

## The results are the same

This is the claim that matters, so it is checked rather than asserted.
`tests/reference/` holds dumps of what the **unmodified** library produces on four
structures — every interaction table under three sets of parameters, plus
`get_neighbors` at all three levels over a deterministic spread of atoms, residues and
chains at three radii. `tests/test_equivalence.py` reproduces each one with this
package and compares them. Order is compared too, not just content.

Beyond that, `tests/test_frames.py` runs a short synthetic trajectory and checks that
analysing the frames in one process — one shared cache, coordinates moving underneath
it — gives exactly what analysing each frame in its own process gives.
`tests/test_cache_key.py` and `tests/test_neighbors.py` go after the two ways a cache
can be wrong: a key too coarse to tell two questions apart, and an index that outlives
what it indexes.

### One honest caveat

The `include_intra=True` ionic tables are **not** reproducible — not here, and not in
the unmodified library either. `interactions.py` collects charged atoms by iterating a
`set` of OpenMM `Atom` objects, which define no `__hash__`, so the iteration order
follows memory addresses. When a residue pair has more than one qualifying atom pair,
which one is reported, and which partner is written first, changes from run to run.
Run the unmodified library twice over the same structure and the same rows move.

The test suite keeps this apart from everything else instead of papering over it: the
`intra` section is compared as a multiset of *unordered* interactions, so a lost
contact, a spurious one or a wrong atom still fails — only the orientation the
baseline itself is free to flip is allowed to differ. Every other section must match
byte for byte. `tests/compare.py` spells this out.

This predates the optimisation and is not fixed here, because fixing it would change
results that published work depends on. DynaPIN is unaffected: it runs with
`include_intra=False`.

## Seeing the network

An interaction table is already a network -- every row is an edge between two
residues -- so `interfacea.network` draws it, and for a trajectory it also says how
much of the run each contact survived.

```python
from interfacea.network import InteractionNetwork

InteractionNetwork.from_table(analyzer.itable).to_html("network.html")
```

For a trajectory, hand it one table per frame, or read DynaPIN's own per-frame output
and let it do the grouping:

```python
InteractionNetwork.from_tables(tables).to_html("network.html")
InteractionNetwork.from_csv("int_pairwise_trajectory.csv").to_html("network.html")
```

Every edge then carries the fraction of frames it was present in, and the page gets a
slider that hides the fleeting ones. In a notebook or in Colab the object draws
itself -- just leave it as the last expression in a cell.

The page is one self-contained file: no CDN, no JavaScript library, nothing fetched
at all, so it opens on a cluster node with no network and it will still open in five
years. Hovering a residue lists its partners and their persistence; clicking pins
that; the interaction types can be switched off one at a time; dragging pans and
Ctrl (or Cmd) with the scroll wheel zooms.

Two chains are drawn as two columns ordered by residue number, which reads far better
for an interface than a force layout and puts the sequence on the page; three or more
fall back to a seeded spring layout, so the same network always draws the same way.
Pass `layout="spring"` or `layout="bipartite"` to decide for yourself.

Colour is chosen for a figure rather than for a dashboard. Nearly every edge in a
drawing is hydrophobic, so that colour is most of the ink on the page and it takes the
calm one, a deep teal; ionic contacts are rare and worth noticing, so they keep a warm
red; hydrogen bonds take the violet. Chains are a blue and an amber. Each trio is
validated against a white surface for colour-vision deficiency and contrast, and
colour is never the only carrier: every node is labelled with its residue and every
edge keeps a dash pattern of its own.

`to_graph()` hands back the `networkx.Graph` if you would rather do your own thing
with it -- nodes carry chain, residue name and number; edges carry per-type frame
counts and persistence.

### Without installing anything

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CSB-KaracaLab/fast-interfacea/blob/main/notebooks/interaction_network.ipynb)

`notebooks/interaction_network.ipynb` runs the whole thing on free Colab: fetch a
structure, prepare it, find the interactions, draw the network, and -- if you upload
DynaPIN's `int_pairwise_trajectory.csv` -- do the same for a trajectory, with
persistence on every edge. Nothing to install and nothing to sign into; the first
cell takes two or three minutes because the k-d tree extension is compiled there.

## Comparing two networks

Wild type against mutant, predicted against experimental, one ensemble against
another: the question is which contacts moved, and these graphs are *labelled*, so it
is set algebra on edges rather than graph matching.

```python
change = wild.compare(mutant, labels=("wild type", "R273H"))
print(change.summary())
change.edges        # one row per contact, biggest change first
change.residues     # one row per residue, with its weighted degree
change.to_html("difference.html")
```

`edges` gives the persistence on each side, the difference, and whether the contact
was gained, lost or kept. `residues` gives each residue's degree and its *weighted*
degree -- the sum of the persistences it carries, which is how much of the interface
it actually holds -- and how that changed. The page draws the difference: blue for
contacts that strengthened, red for ones that weakened, solid when they appeared or
disappeared outright, grey hairlines for the backbone that did not move, and
thickness for the size of the change.

**A Jaccard on its own means nothing.** Two things move an interface network with no
biology behind them, and both are larger than people expect.

*Cutoffs.* On 1YCR, moving only the hydrophobic cutoff by 0.2 Å takes the interface
from 19 contacts to 30 — a Jaccard of 0.79 to 0.80 against itself, with the structure
untouched. That one cannot be read off a finished graph; run the analysis again at a
slightly different cutoff and see what your own system does.

*Sampling.* A trajectory does not score 1.0 against itself either. `split_half_floor`
splits the frames in half at random, many times over, and compares the halves:

```python
from interfacea.compare import split_half_floor

floor = split_half_floor(wild, replicates=40)
print(change.summary(floor=floor))
```

Whatever it reports is what "nothing happened" looks like for that run. Report the
comparison against it, never on its own.

Two traps are caught rather than reported as findings. **Residue numbering** is
whatever was in the file: the same complex prepared two ways can come out numbered
two ways, and then every contact reads as changed — `compare` refuses, per chain,
when a chain shares no residue number with its counterpart and the evidence says
renumbering rather than a moving interface. **Chain identifiers** can be swapped by a
docking or prediction run, and in a homodimer they were arbitrary to begin with;
`chain_map="auto"` tries every assignment and keeps the one that fits. A mutation is
neither: matching is on chain and number by default, so one mutated residue is one
residue that changed rather than one lost and one gained, and the tables mark it.

One number is also not the point. In a run where a contact fell from 90% of the
frames to 20% and nothing appeared or vanished, the plain Jaccard is 1.00 — the
contact *set* is identical — while the weighted Jaccard is 0.85 and the edge table
puts that contact at the top. Read the tables.

## Installing

A C compiler is needed, for the k-d tree extension — the same requirement upstream
interfacea has.

```bash
pip install git+https://github.com/CSB-KaracaLab/fast-interfacea.git
```

Or from a checkout:

```bash
git clone https://github.com/CSB-KaracaLab/fast-interfacea.git
cd fast-interfacea
pip install .
```

The dependencies are `networkx`, `numpy`, `openmm`, `pandas` and `pdbfixer`; the last
two are easiest from conda-forge.

## Using it

Exactly as before — the import name has not changed:

```python
import interfacea as ia

mol = ia.read("complex.pdb")
analyzer = ia.InteractionAnalyzer(mol)
analyzer.get_hbonds(strict=True)
analyzer.get_hydrophobic()
analyzer.get_ionic()
print(analyzer.itable._table)
```

With DynaPIN, install this instead of the vendored `interfacea_src/` and change
nothing else.

One visible difference, and it is not a result: the `DEBUG` lines the group matching
emits now appear on a cache miss only, so a trajectory logs its first frame and then
falls quiet.

`interfacea.functional_groups.clear_match_cache()` empties the cache. Tests need it;
ordinary use does not.

## Running the tests

```bash
pip install -e ".[test]"
pytest tests -q
```

The four equivalence structures take about twenty seconds in total.

## Licence and credit

Apache 2.0, as upstream. interfacea is by João Pedro Rodrigues
([JoaoRodrigues/interfacea](https://github.com/JoaoRodrigues/interfacea)); the copy
this package was taken from is the one vendored in DynaPIN, which had already diverged
from upstream. `NOTICE` lists every change, as the licence requires.

Maintained by the [Karaca Lab](https://github.com/CSB-KaracaLab) at the Izmir
Biomedicine and Genome Center.
