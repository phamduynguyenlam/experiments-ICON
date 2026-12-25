# LABS and categorical Graph Coloring

LABS maximizes the untransformed merit factor `n^2 / (2 sum_k C_k^2)`, with
`s=2*x-1`, `C_k=sum_i s_i*s_(i+k)` for lags 1 through n-1. This is the
[IOH-PBO F18 formula](https://iohprofiler.github.io/IOHproblem/PBO), without
IOH instance transformations. Instance 0 is analytic, independent of the
solver seed, requires n>=2 and no files. Epistasis is unused. Evaluation
uses double-precision zero-padded FFT correlations rounded to integer sums;
tests compare against direct sums for n=2,3,8,64,128. No optimum is assumed.

```powershell
python -u main.py --problem labs --n 64 --teacher-prior mutation --teacher-proposal mutation --teacher-mutation-eps 0.075 --budget 10000 --dedup-evaluations off --device cuda:0 --seed 0
python -u main.py --problem labs --n 128 --teacher-prior mutation --teacher-proposal mutation --teacher-mutation-eps 0.075 --budget 10000 --dedup-evaluations off --device cuda:0 --seed 0
```

Graph Coloring maximizes negative monochromatic-edge count. Each variable
is one vertex, encoded directly as color IDs 0..C-1, with `--colors C`.
There is no binary expansion. ICON's classifier and policy receive the
cardinalities and evaluated scores, not the graph edges. Mutation uniformly
resamples a color in the same encoding; it may resample the current color.
Color-permuted solutions remain distinct encodings.

Use `--problem graph-coloring --n N --colors C --instance-path graph.col`.
N must match the DIMACS vertex count. Only instance ID 0 is used; identify a
different graph by its file path. Without an override, the bundled graph
is `problems/graph_coloring/myciel3.col`, N=11. `colors` is limited to 2..256
to match the classifier's existing byte-based solution keys. Epistasis is unused.

The parser accepts comments, a `p edge N M` (or `p edges`) header, and M
distinct `e u v` records with 1-based vertex IDs. Files listing every edge
once in each direction are supported and counted as undirected edges. Duplicate records,
loops, invalid IDs, inconsistent counts and weighted/list-coloring extensions
are rejected rather than silently changing the objective. Only evaluator
metadata stores the graph path/checksum and counts. A zero-conflict score
is the upper bound; attainability depends on graph and C, so no global
optimum value is asserted for arbitrary supplied graphs.

The bundled myciel3 file comes from the
[DIMACS instance collection](https://mat.tepper.cmu.edu/COLOR/instances.html).
Its source URL and SHA-256 are stored in the adjacent `.source.json`.
The catalog also includes DIMACS miles250, miles500 and miles1000. They have
128 vertices and respectively 387, 1170 and 3216 undirected edges. Select
the desired file using `--instance-path` and choose `--colors` explicitly.

```powershell
python -u main.py --problem graph-coloring --n 11 --colors 4 --teacher-prior mutation --teacher-proposal mutation --teacher-mutation-eps 0.075 --budget 10000 --dedup-evaluations off --device cuda:0 --seed 0
python -u baseline/main_nevergrad.py --algorithm NGOpt --problem labs --n 128 --budget 10000 --seed 0
python -u baseline/main_nevergrad.py --algorithm NGOpt --problem graph-coloring --n 11 --colors 4 --budget 10000 --seed 0
```

Both evaluators are shared by ICON, Nevergrad and the PBIL/MIMIC/BOA runners.
Upstream PBIL is binary-only: use it for LABS or two-color instances, and use
MIMIC/BOA or Nevergrad when C>2. Unsupported PBIL cardinalities fail explicitly.
Native RL-EDA/VSD entry points retain their existing problem interfaces.
Minimizing baseline optimizers receive negative fitness. FE counts attempted
solutions, and only normally evaluated solutions enter the classifier history.
