# ICON

ICON is a framework with two official variants sharing one training pipeline:
**ICON-C** normalizes candidates separately for each reference; **ICON-G**
normalizes jointly over all reference/candidate pairs. `--algorithm icon-c`
is the default, and `--algorithm icon-g` selects global normalization.


ICON runs online black-box combinatorial optimization with one masked
autoregressive MLP per variable. The runtime supports classifier NLL, simultaneous PPO + NLL,
sequential PPO then NLL, and evaluated teacher acquisition:

ICON and VSD-AR share the [incremental AR sampler](docs/ar_sampler.md), enabled
after CPU/CUDA equivalence checks and synchronized runtime benchmarks.

- **ICON-C** fits fresh PPO and conditional NLL from a
  classifier-weighted teacher panel. This is the default algorithm; it uses
  hidden 20, one layer, fixed natural order.
- **ICON-G** uses global reference/candidate normalization with the same PPO/NLL pipeline.
- **Teacher NLL** fits the joint NLL of endpoints drawn from a frozen
  classifier-weighted panel, with prefix KL. The classifier can use either
  a fitness threshold or a pair of encodings.

```powershell
python -m pip install -e ".[dev]"
python -u main.py --device cuda:0 --seed 0
```

See the [CLI](docs/cli.md), [classifier teacher](docs/teacher_actors.md). ICON and the standalone
[RL-EDA baseline](baseline/RL-EDA/UPSTREAM.md) share the
[benchmark catalog](problems/README.md). NAS setup is described
[in the NAS-Bench-101 guide](docs/nasbench101.md).

The classifier teacher also supports an [evaluated-batch mutation
panel](docs/mutation_teacher.md) for sequential and simultaneous PPO + NLL.

Training writes `config.json`, `metrics.csv`, `metrics.txt`, and `summary.json`
to each run directory. It does not save a checkpoint or support resume.
`population_best_hamming_mean` is the mean number of variables differing between
the evaluated population and the best-so-far solution, after updating that
incumbent with the current batch. It is not divided by the problem dimension;
categorical variables count as one difference regardless of their values.

Plot one benchmark using separate problem, size and interaction flags:

```powershell
python plot.py runs baseline/results --problem qubo --n 128 --k 5 --out figures
python plot.py runs baseline/results --problem nk --n 128 --k 4 --out figures
python plot.py runs baseline/results --problem nk3 --n 128 --k 4 --out figures
python plot.py runs baseline/results --problem labs --out figures
python plot.py runs baseline/results --problem graph-coloring --k 8 --out figures
python plot.py runs baseline/results --problem nasbench101 --out figures
```

Defaults are `--n 128 --k 0 --metric best`. QUBO uses k as its instance type;
NK/NK3 use k as epistasis; graph coloring uses k as the color count (0 means
infer a single graph from the inputs). NAS has a fixed encoding and does not
use n/k to filter it. LABS ignores k. No benchmark name includes n or k.
Only methods with all 50 matched runs (five instances, seeds 0--9) are exported
for QUBO/NK/NK3; other benchmarks require seeds 0--9. Incomplete methods are
reported and skipped. For NK256 K=4 the historical instance labels 0--4 map to
five matched instances. Metrics are CSV column names; `best` is best-so-far.
`--metric unique_solution_ratio` derives unique solutions divided by FE from
each run; runs missing either column are skipped and reported.

The two ablation modes are `conditioning` and `policy-components`:

```powershell
python plot.py runs --problem qubo --k 5 --ablation conditioning --show
python plot.py runs --problem nk --k 4 --ablation policy-components --show
```

Files are written directly to figures and overwritten on rerun, named
`{problem}-n{n}-k{k}-{mode}.png` and `.pdf`, with a matching selection manifest.
Mode is `baseline`, `conditioning`, or `policy-components`. Metrics other than
`best` append `-{metric}` to both figure and manifest names (for example,
`nk-n128-k4-baseline-mean_reward.pdf`), so they do not overwrite best curves.
The manifest records the metric. Baseline legends
remain in the shared panel:

```powershell
python plot.py --main-legend --out figures
```

Run the last command after generating all eight main panels. It writes
`main-comparison-legend.pdf` and `.png` as one horizontal, four-column legend
to place beneath all eight panels. Its JSON file maps the shorter display names to the
colors of the full optimizer names.

```powershell
python -m pytest -q
```
