# Benchmark catalog

[LABS and Graph Coloring](../docs/labs_coloring.md) are supported by ICON and
the shared Nevergrad/EDA runners. LABS is analytic. `graph_coloring/` contains
the DIMACS myciel3 example and its source provenance; other DIMACS files can
be selected with `--instance-path`.

Analytic binary [LeadingOnes](../docs/discrete_benchmarks.md) is also
available through ICON and the shared Nevergrad/EDA runners. It requires no
instance files and uses instance `0` with the alternating target `0101...`.

ICON and the baseline runners load benchmark data here.
The original RL-EDA instance utilities are retained in
`legacy_rl_eda/instance_tools/`.
Upstream URLs in provenance metadata refer to the original repository paths.

| Directory | Coverage | Instance IDs |
| --- | --- | --- |
| `QUBO/` | RL-EDA PUBOi, `n=64,128,256`, types `0–5`. Original JSON and verified text representations. | `1–10` for n=64 and most n=128 types. n=256 and n=128 types 2, 3, 4 and 5 use test IDs `1–5`. |
| `nk/`, `nk3/` | Binary and ternary NK for `(n,K)=(64,1),(128,4),(128,5),(256,4),(256,5)`. | Binary NK128 K=4/K=5 and both NK256 K=4 variants: `1–5`. Other shapes: `0–9`. |
| `NASBench101/` | Local official 108-epoch TFRecord and SQLite index. | `0` |
| `BoT/` | Best-of-Traps with `n=80`, `k=5` and 1, 2, 4 or 8 modes. | `0` |

For QUBO `n=128, t=5`, local instances `1,2,3,4,5` contain upstream
instances `1,4,5,9,10`, respectively. `QUBO/catalog.csv` retains each original
source URL and checksum so the renamed instances remain verifiable.

QUBO128 type 5 also has **instance 0 reserved for VSD validation/tuning**.
It was generated independently with seed `20261228` using the PUBOi generator
at commit `12a2e78ca18f4250951e9c4ac7e287c6f81f67ee`, with the same size,
importance, clause count, factor, portfolio probabilities, shift and weight
parameters as local test instance 1. It is excluded from the test IDs 1--5
used by plots. JSON/TXT metadata records `split=validation`, generator source
hashes and library versions. Regenerate with
`python scripts/generate_qubo_validation.py --generator-dir PATH_TO_PUBOI/src/generator`.
The catalog source URL for instance 0 refers to the generator, rather than an
upstream instance file; `source_sha256` hashes the locally generated JSON.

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

For QUBO `n=128, t=4`, local IDs `1,2,3,4,5` contain upstream instances `1,3,6,7,9`, respectively. Upstream URLs and source hashes retain their original identities.

QUBO256 type 4 additionally includes original instances 6-10; IDs 1-10 are available for this shape. Other QUBO256 types retain IDs 1-5.

QUBO256 types 0, 2, 3 now have local IDs 1-15. IDs 1-5 are the original RL-EDA data; IDs 6-15 are newly generated with the pinned PUBOi generator and matching type parameters (see scripts/generate_qubo_sweep.py).

For QUBO `n=128, t=2`, local IDs `1,2,3,4,5` contain upstream instances `1,3,8,9,10`, respectively. Upstream URLs and hashes retain the original identities.

For QUBO `n=128, t=3`, local IDs `1,2,3,4,5` contain upstream instances `2,3,5,7,10`, respectively. Upstream URLs and hashes retain their original identities.
