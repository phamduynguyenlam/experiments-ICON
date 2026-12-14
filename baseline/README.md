# Baseline entry points

Run Nevergrad from the repository root:

```powershell
python baseline/main_nevergrad.py --algorithm DiscreteDE --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --seed 0
```

Install `nevergrad` in the execution environment first. The runner reads
`problems/` and writes under `baseline/results/results_nevergrad_final/`,
independently of the working directory. Result names use the common naming
helper and Asia/Saigon timestamps. QUBO starts at instance 1; NK/NK3 at 0.
Use `--instance 1` to run only instance 1 on either benchmark (one instance is
the default). `--instances N` runs N consecutive instances, each with its own
FE budget. Common flags match `main.py`: `--algorithm`, `--problem`, `--n`,
`--epistasis`, `--instance`, `--budget`, `--seed`. `--log-every` counts FE
for this sequential ask/tell runner; it defaults to 100 and includes final FE.
The old positional arguments and underscore flags have been removed.
The runner reuses the upstream Walsh and NK evaluators by explicit file imports.
Its legacy NAS branch still requires `bbdob` and reads the local 108-epoch TFRecord.

Other upstream runners remain in `RL-EDA/source_code/`:

- `main_rl_eda.py`: RL-EDA plus factory strategies UMDA and PBIL.
- `main_baseline_edas.py`: PBIL, MIMIC and BOA, using the bundled `eda/` package.

These other runners have not been relocated. The legacy EDA runner still has
upstream relative input/output paths; its commands need a separate adapter
before they can use the current catalog directly.
