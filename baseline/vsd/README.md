# VSD adapted to black-box combinatorial optimization

Install from the repository root: `python -m pip install -e ".[vsd]"`.
Run `python baseline/main_vsd.py --help` for configuration.
Import and smoke checks used BoTorch 0.18.1 and GPyTorch 1.15.2.

The default policy has one MLP per variable, width 20, one hidden layer, fixed
order, no latent, and no output uniform mixture. NAS uses 21 binary edges and
five three-way operations. QUBO/NK use the same catalog as ICON.

`--policy ar` selects that default. `--policy mf` selects the upstream
`MultiCategoricalProposal`: independent trainable categorical logits, with
invalid categories masked for mixed-cardinality encodings such as NAS.
Sampling all variables is parallel. The logs identify this variant as `VSD-MF`;
`hidden` and `layers` only affect the AR policy. Prior fitting, CPE, acquisition,
REINFORCE, early stopping and FE accounting use the same runner for both.

```powershell
python -u baseline/main_vsd.py --policy mf --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --batch-size 10 --initial-samples 100 --cpe-steps 50 --search-steps 50 --gradient-samples 100 --device cuda:0 --seed 0
```

The initial 100 uniform samples consume FE. Upstream `fit_ml` learns a prior;
the prior is then frozen and copied to initialize the search distribution.
Each round fits upstream `NNClassProbability` (hidden 64) using `fit_cpe` on
evaluated history, then calls `generate_candidates_reinforce` with upstream
`VariationalSearchAcquisition`. Its objective is log probability of improvement
minus `kl_weight` times joint log search/prior ratio. All fit/search calls use
upstream stopping. Defaults match the vendored solver's stopping and sampling
settings except the short CPE and search caps: prior `maxiter=20000, n_window=200`, CPE `maxiter=50,
n_window=2000`, search `maxiter=50, n_window=3000`, and 512 REINFORCE samples.
Override them with `--prior-steps`, `--cpe-steps`, `--search-steps`,
`--prior-window`, `--cpe-window`, `--search-window`, and `--gradient-samples`.
The upstream CPE and search caps are 10000 and 20000; select
`--cpe-steps 10000 --search-steps 20000` to restore them. With the default
caps of 50 and windows of 2000/3000, both stages reach their caps before
the first convergence check.
Convergence checks start after `n_window + 1` losses; the max-step limit can
stop earlier. Older adapter runs used 1000-step caps, 100 gradient samples,
and the library's 10-step window. This alignment concerns stopping and
sampling. Training batches and optimizers also follow the vendored solver:
prior batch 64 with AdamW weight decay 1e-4, CPE batch 32 with AdamW weight
decay 1e-6, and search Adam with weight decay 0. All use learning rate 1e-3.
Overrides are `--prior-batch-size`, `--cpe-batch-size`, `--prior-weight-decay`,
`--cpe-weight-decay`, and `--search-weight-decay`. Evaluation `--batch-size`
remains separate (default 10). Config records these resolved values and the
optimizer names. Historical adapter runs used the fit-function batch defaults
(prior 512, CPE 256) and implicit AdamW weight decay rather than solver defaults.

Report this baseline as **VSD adapted to black-box combinatorial optimization**.
The AR variant shares ICON's generative architecture while retaining the VSD
solver's default optimizer, stopping, and training batch configuration. It is
not an exact reproduction of the original VSD experiments: benchmarks, policy
architecture, evaluation protocol, and optional uniform prior are adaptations.
The archive percentile anneals from .5 to .95 across remaining rounds, with
upstream min-positives semantics and labels `fitness >= threshold`.

Early stopping is enabled independently for prior, CPE and search by default.
Use `--prior-early-stopping`, `--cpe-early-stopping`, and
`--search-early-stopping`, or their `--no-...` forms, to configure each stage.
Disabling a stage's stopping runs its configured number of steps exactly.
The three resolved booleans are saved in config; actual counts are in `vsd.csv`.
The old shared `--early-stopping` / `--no-early-stopping` remains a hidden
compatibility alias; explicit per-stage options take precedence in any order.
This optional behavior is implemented in the compatibility stopping wrapper;
the upstream training loops remain unchanged.

Use `--prior learned` (default) for that frozen learned KL reference, or
`--prior uniform` for the joint density `-sum(log(action_size))`. Uniform means
uniform over the benchmark encoding, including invalid NAS architectures.
Uniform skips `fit_ml` entirely and keeps the search network's initialization;
`prior_steps` and `prior_seconds` in `vsd.csv` are zero. Initial uniform
evaluations still consume FE and enter classifier history. Learned prior fits
the initial data as before. `prior_type`, `prior`, and `search_initialization` distinguish
the KL reference from policy initialization. Uniform prior works with AR and MF.

```powershell
python -u baseline/main_vsd.py --prior uniform --policy ar --problem qubo --n 128 --epistasis 5 --instance 0 --budget 10000 --batch-size 50 --initial-samples 100 --hidden 20 --layers 1 --cpe-early-stopping --no-search-early-stopping --search-steps 50 --kl-weight 0.1 --device cuda:0 --seed 0
```

Only initial solutions and final candidates call the oracle. Dedup is off;
repeated draws consume FE and are evaluated again, matching the current ICON
comparison. NAS uses random single-repeat validation fitness. No candidate
ranking or extra oracle panels are introduced. The last batch uses remaining FE.

Outputs use shared CONFIG/TRAIN/DONE logs, maximizing raw fitness, metrics.csv,
and summary best-so-far at 1000/2000/5000/10000 FE. `vsd.csv` additionally records
threshold, percentile, actual training steps, CPE/search time, duplicate rate,
and additional draws (zero). No checkpoints are saved.

Example (PowerShell, repository root):

```powershell
python -u baseline/main_vsd.py --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --batch-size 10 --hidden 20 --layers 1 --initial-samples 100 --device cuda:0 --seed 1
```

For NK use `--problem nk --n 128 --epistasis 4 --instance 1` (or K=5).
For NAS use `--problem nasbench101 --n 26 --instance 0`.
For LABS use `--problem labs --n 128 --instance 0`; this analytic benchmark
has no instance file and requires `n >= 2`.
For DIMACS graph coloring use `--problem graph-coloring --n 128 --colors 8
--instance 0 --instance-path problems/graph_coloring/miles250.col`. Both AR and
MF use categorical variables with the requested number of colors. Fitness is
negative conflict count, maximized toward zero. The evaluator validates the
file's vertex count against `--n`. For miles500 use 20 colors and its `.col`
path. All graphs share the same FE and optimization pipeline.
Report prior/CPE/search runtime and step counts alongside FE. The defaults are
an initial comparison configuration; tune KL weight and convergence limits on
separate development seeds. See UPSTREAM.md for source and compatibility edits.
