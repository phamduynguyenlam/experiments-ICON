# Best-of-Traps

BoT maximizes the best score across several concatenated traps. Each component
has its own target bitstring and permutation of variables. A block with all
k bits matched scores k. A block with u < k matches scores k - 1 - u.
The maximum raw fitness is n, attained by each stored target.

The bundled instances use n=80, k=5, instance 0, and instance seed 123.
The M=1,2,4,8 files share their leading components. The policy seed is
independent of the instance seed.

```powershell
python scripts/generate_bot.py --n 80 --bot-k 5 --bot-modes 4 --instance 0 --instance-seed 123
```

Run from the repo root in PowerShell. Change both `--bot-modes` and the file
name when switching the number of components.

```powershell
$instanceFile = 'problems/BoT/bot_n80_k5_m4_i0.json'

python -u main.py --problem bot --n 80 --bot-k 5 --bot-modes 4 --instance-path $instanceFile --instance 0 --device cuda:0 --seed 0

```

Each evaluated bitstring uses one FE, including duplicates. The oracle reports
raw fitness to the optimizer. Logs also report `best_normalized`, exact target
coverage, and the FE at which the first or final target was found. Coverage
counts distinct evaluated bitstrings that equal stored targets.
