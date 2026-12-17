# ICON

ICON runs online black-box combinatorial optimization with one masked
autoregressive MLP per variable. The runtime supports empirical replay, classifier NLL, simultaneous PPO + NLL,
sequential PPO then NLL, and evaluated teacher acquisition:

- **Classifier CT-NLL** fits fresh PPO and conditional NLL from a
  classifier-weighted teacher panel. This is the default algorithm; it uses
  hidden 20, one layer, fixed natural order and `d_H=0` (no classifier Hamming filter).
- **Replay CT-NLL** fits fresh PPO and empirical conditional replay NLL
  with prefix KL.
- **Teacher NLL** fits the joint NLL of endpoints drawn from a frozen
  classifier-weighted panel, with prefix KL. The classifier can use either
  a fitness threshold or a pair of encodings.

```powershell
python -m pip install -e ".[dev]"
python -u main.py --device cuda:0 --seed 0
```

See the [CLI](docs/cli.md), [replay formulation](docs/continuous_replay.md)
and [classifier teacher](docs/teacher_actors.md). ICON and the standalone
[RL-EDA baseline](baseline/RL-EDA/UPSTREAM.md) share the
[benchmark catalog](problems/README.md). NAS setup is described
[in the NAS-Bench-101 guide](docs/nasbench101.md).

The classifier teacher also supports an [evaluated-batch mutation
panel](docs/mutation_teacher.md) for sequential and simultaneous PPO + NLL.

Training writes `config.json`, `metrics.csv`, `metrics.txt`, and `summary.json`
to each run directory. It does not save a checkpoint or support resume.

```powershell
python -m pytest -q
```
