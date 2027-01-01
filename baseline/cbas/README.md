# CbAS-AR

PyTorch adaptation of Conditioning by Adaptive Sampling (Brookes, Park and
Listgarten, ICML 2019) to online combinatorial optimization. References are
[Equations 8–9](https://proceedings.mlr.press/v97/brookes19a/brookes19a.pdf),
[Algorithm 1](https://proceedings.mlr.press/v97/brookes19a/brookes19a-supp.pdf),
and the official [weighted_ml_opt](https://github.com/dhbrookes/CbAS/blob/master/src/optimization_algs.py)
and [ensemble utilities](https://github.com/dhbrookes/CbAS/blob/master/src/util.py).

The search policy uses one MLP per variable, hidden width 20, one hidden layer,
natural order, no latent, and uniform mix zero. Joint likelihoods are exact for
the encoding, including mixed cardinalities. Sampling uses the shared incremental
AR implementation. This package does not import VSD, BoTorch, TensorFlow or Keras.

Each run evaluates 100 initial uniform samples (included in the FE budget), then
fits a warm-started Gaussian ensemble on all evaluated observations before each
round. Each member uses one-hot inputs, a 64-unit ReLU layer and mean/positive
variance outputs. Fitness mean/std are fixed from warmup. Members each receive
50 Adam updates with independently sampled minibatches of 32. Moment matching
includes both within-member and between-member variance.

Each round samples a panel of 128 from the current search distribution, updates
the nondecreasing threshold from the 0.9 quantile of predicted means, and freezes
the normalized weights proportional to `p0(x)/q_round(x) * P(f(x) >= threshold)`.
Weights use float64 log-space arithmetic with no clipping or cutoff. Invalid
weights cause an explicit error. The policy receives 50 full-panel Adam updates
using weighted **joint** NLL, with a new optimizer each round and gradient norm
cap 10. Ten draws from the updated policy are evaluated and appended to the
archive. Panel predictions consume no FE. The last evaluation batch is shortened
to fit the remaining budget. Duplicate queries consume FE.

This is an online adaptation: the probabilistic oracle is refitted on evaluated
history each round, and the generator is AR rather than the original VAE. The
self-normalized importance estimator has finite-panel bias. The default prior
is exact uniform and only the policy output layer is zero-initialized, so the
initial search distribution equals that prior. `--prior learned` instead fits
the initial observations and freezes a copy. Its AdamW lr, batch size 64 and
weight decay 1e-4 match the VSD learned-prior configuration. Prior fitting runs
the specified number of steps (default 20,000), without early stopping. Oracle
and search defaults are experimental protocol choices for the comparison, not
a reproduction of the original protein-design experiments.

```powershell
python -u baseline/main_cbas.py --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --device cuda:0 --seed 0
```

`--oracle-members 1` selects the single-member ablation. All six shared benchmark
families are supported. NAS requires `--n 26 --instance 0` and local benchmark
data. LABS and graph coloring use instance 0. Graph coloring accepts `--colors`
and `--instance-path`. Initial samples default to 100, matching the VSD adapter
and comparison logs. Equal search step counts do not imply equal compute: five
ensemble members each receive 50 updates, compared with one VSD classifier.

The shared logger writes config, metrics, summary and CONFIG/TRAIN/DONE text
under `baseline/results/cbas-cbas_<problem>_<time>/`. `cbas.csv` includes raw and
normalized thresholds, ESS, max weight, mean prediction, improvement probability,
NLL, actual steps, candidate draws and separate timings. CUDA timings synchronize
the device. Config records frozen fitness normalization statistics. No checkpoint
is produced. Main comparison plots select only the documented uniform-prior,
five-member default configuration and require the usual matched run counts.

Validation uses temporary directories. Run `python -m pytest -q tests/test_cbas.py`.
