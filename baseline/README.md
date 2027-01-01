# Baseline entry points

Run Nevergrad from the repository root:

```powershell
python baseline/main_nevergrad.py --algorithm DiscreteDE --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --seed 0
```

Install `nevergrad` in the execution environment first. The runner reads
`problems/` and writes under `baseline/results/<algorithm_problem_start-time>/`,
independently of the working directory. Result names use the common naming
helper and Asia/Saigon timestamps. QUBO starts at instance 1; NK/NK3 at 0.
Use `--instance 1` to run only instance 1 on either benchmark (one instance is
the default). `--instances N` runs N consecutive instances, each with its own
FE budget. Common flags match `main.py`: `--algorithm`, `--problem`, `--n`,
`--epistasis`, `--instance`, `--budget`, `--seed`. `--log-every` counts FE
for this sequential ask/tell runner; it defaults to 10 and includes final FE.
The old positional arguments and underscore flags have been removed.
Both runners use ICON's shared evaluators and the `problems/` catalog. NAS uses
random single-repeat accuracy and invalid architectures score zero, as in ICON.
New NAS logs therefore differ from the old `bbdob` runner's evaluator convention.
Nevergrad receives `-fitness` in `tell`; all logs and reports show maximizing
raw fitness. No existing result files are converted or overwritten.

Each instance creates its own directory with `config.json`, `metrics.csv`,
`metrics.txt` and `summary.json`. Terminal and `metrics.txt` mirror the same
CONFIG/TRAIN/DONE lines, with `fe`, `best`, `mean_reward` first in progress lines.
CSV records every ask/tell evaluation for Nevergrad, and every population for
EDAs. Nevergrad's `mean_reward` is the current candidate's fitness (population 1);
EDA `mean_reward` is the evaluated population mean. `--log-every` is an FE
interval: EDAs print at the first population boundary reaching that interval.
Final FE is always logged, including a final partial EDA population. That partial
population is evaluated but does not trigger an incomplete optimizer update.
Best-so-far is also reported at 1000, 2000, 5000 and 10000 FE when reached.
`--out PATH` is an exact directory override for one instance. New logs can be
read by `plot.py` alongside ICON logs.

Run PBIL, MIMIC, or BOA through `baseline/main_baseline_edas.py`:

```powershell
python baseline/main_baseline_edas.py --algorithm PBIL --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --seed 0
```

The runner uses the shared catalog and maximizing logger. It accepts ICON-style
flags and also preserves published upstream positional commands. PBIL/MIMIC/BOA retain
their upstream population sizes and optimizer settings, rather than using ICON's
population 10 or its 50 Adam steps.

The implementation in `baseline/eda/` comes from the EDA package bundled in
[GoudetOlivier/RL-EDA](https://github.com/GoudetOlivier/RL-EDA/tree/eabe59991cc974290e03cbdbcb69e6f4a17ba2f0/source_code/eda).
Historical PBIL text logs are in `legacy_eda_logs/`.
