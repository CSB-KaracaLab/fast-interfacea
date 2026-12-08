# Reference dumps

Each `.txt` here is the output of `../dump.py` run against the **unmodified**
interfacea this package was derived from -- the copy vendored in
[DynaPIN](https://github.com/CSB-KaracaLab/DynaPIN) under `interfacea_src/`, which is
itself a modified descendant of [upstream
interfacea](https://github.com/JoaoRodrigues/interfacea). The baseline is that copy
and not upstream's master, because that copy's behaviour is what DynaPIN's published
results depend on.

`test_equivalence.py` reproduces each dump with this package and compares them.
They are the yardstick, so regenerate them only when the baseline itself changes --
never to make a failing test pass. To regenerate:

```bash
git clone https://github.com/CSB-KaracaLab/DynaPIN /tmp/dynapin
cd /tmp/dynapin/interfacea_src && python setup.py build_ext --inplace
cd /path/to/fast-interfacea/tests
for s in 1ycr_prepped 2nla_prepped 2a9k_prepped 6m0j_prepped; do
    PYTHONPATH=/tmp/dynapin/interfacea_src python dump.py data/$s.pdb reference/$s.txt
done
```

One caveat worth knowing before comparing anything by eye: the `intra` tables are not
reproducible even by the baseline against itself, because `interactions.py` iterates a
`set` of OpenMM `Atom` objects, whose order follows memory addresses. `compare.py`
explains this in full and compares that section as unordered interactions.
