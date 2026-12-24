# Benchmark catalog

[LABS and Graph Coloring](../docs/labs_coloring.md) are supported by ICON and
the shared Nevergrad/EDA runners. LABS is analytic. `graph_coloring/` contains
the DIMACS myciel3 example and its source provenance; other DIMACS files can
be selected with `--instance-path`.

Analytic binary [LeadingOnes](../docs/discrete_benchmarks.md) is also
available through ICON and the shared Nevergrad/EDA runners. It requires no
instance files and uses instance `0` with the alternating target `0101...`.

Both `main.py` and the vendored RL-EDA runner load benchmark data here.

| Directory | Coverage | Instance IDs |
| --- | --- | --- |
| `QUBO/` | RL-EDA PUBOi, `n=64,128,256`, types `0–5`. Original JSON and verified text representations. | `1–10`, except `n=128, t=5`: selected local IDs `1–5` |
| `nk/`, `nk3/` | Binary and ternary NK for `(n,K)=(64,1),(128,4),(128,5),(256,4),(256,5)`. | Binary NK128 K=4/K=5: `1–5`; other shapes: `0–9` |
| `NASBench101/` | Local official 108-epoch TFRecord and SQLite index. | `0` |
| `BoT/` | Best-of-Traps with `n=80`, `k=5` and 1, 2, 4 or 8 modes. | `0` |

For QUBO `n=128, t=5`, local instances `1,2,3,4,5` contain upstream
instances `1,4,5,9,10`, respectively. `QUBO/catalog.csv` retains each original
source URL and checksum so the renamed instances remain verifiable.

For binary NK128 K=4, local instances `1,2,3,4,5` use generation seeds
`0,2,3,4,8`. For K=5 they use seeds `1,2,3,8,9`. The optimizer seed is
independent. Each `.generated.json` records the original generation seed and the SHA-256 checksum
of the corresponding instance. Regenerate or verify the files from the repo
root with `python scripts/generate_rl_eda_nk.py --catalog`.

The earlier RL-EDA NK files are in `legacy_rl_eda/nk/`. To reproduce a run
on those files, pass the archived instance directory through `--instance-path`.
For example, choose `problems/legacy_rl_eda/nk/256/4` for an earlier NK256 K=4
comparison. The new NK catalog uses different landscapes from earlier runs.

ICON resolves the catalog from the problem shape. `--instance-path` overrides
the lookup. Unbundled synthetic shapes use deterministic generation controlled
by `--instance` and `--instance-seed`.
