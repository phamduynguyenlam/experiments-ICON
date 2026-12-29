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

Plot completed ablations with matched instance/seed pairs (excluding Hamming
distance ablations):

```powershell
python plot.py runs --problem qubo --ablation all --show
```

`--ablation` accepts `margin`, `batch-mean`, `acquisition`, `normalization`, or
`all`. Problems are `qubo`, `nk128k4`, `nk128k5`, and `nasbench101`.
NAS comparisons and ablations use the first ten seeds (0--9). The main NAS
panel includes VSD alongside the retained baselines.
The main NAS ICON-C curve uses the current mutation default (approximately
0.347), excluding legacy epsilon 0.075 runs. ICON-G is omitted from that
panel until matching runs are selected.
Historical VSD NAS logs labeling the single dataset as instance 1 are matched to instance 0 during
plot selection; source logs remain unchanged. The main output prefix is
`nasbench101-10seeds`.
Figures and selection manifests go directly into `figures/`. `all` skips
groups without matched completed runs. Acquisition variants may also differ
in score transform and warmup; this comparison does not isolate acquisition
alone. The normalization group compares ICON-C and ICON-G.

Main comparison plots omit the in-panel legend. Baselines use matched
instance/seed pairs. `DiscreteLengler2OnePlusOne` and
`Neural1MetaModelLogNormal`, and `LPCMA` are temporarily hidden from plots and the shared
legend; their research logs are retained:

```powershell
python plot.py runs baseline/results --problem qubo --out figures
python plot.py runs baseline/results --problem qubo256k5 --out figures
python plot.py --main-legend --out figures
```

Run the last command after generating all eight main panels. It writes
`main-comparison-legend.pdf` and `.png` as one horizontal, four-column legend
to place beneath all eight panels. Its JSON file maps the shorter display names to the
colors of the full optimizer names.

```powershell
python -m pytest -q
```
