# Baseline entry points

Run Nevergrad from the repository root:

```powershell
python baseline/main_nevergrad.py DiscreteDE QUBO 128 5 --nb_instances 1 --budget 10000 --seed 0
```

Install `nevergrad` in the execution environment first. The runner reads
`problems/` and writes under `baseline/results/results_nevergrad_final/`,
independently of the working directory. Result names use the common naming
helper and Asia/Saigon timestamps. QUBO starts at instance 1; NK/NK3 at 0.
The runner reuses the upstream Walsh and NK evaluators by explicit file imports.
Its legacy NAS branch still requires `bbdob` and reads the local 108-epoch TFRecord.

Other upstream runners remain in `RL-EDA/source_code/`:

- `main_rl_eda.py`: RL-EDA plus factory strategies UMDA and PBIL.
- `main_baseline_edas.py`: PBIL, MIMIC and BOA, using the bundled `eda/` package.

These other runners have not been relocated. The legacy EDA runner still has
upstream relative input/output paths; its commands need a separate adapter
before they can use the current catalog directly.
