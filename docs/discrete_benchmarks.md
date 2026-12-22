# LeadingOnes and Jump

Both benchmarks maximize raw fitness on binary strings, with target
`t[i] = i % 2` (zero-based): `0101...`. They are deterministic analytic
functions, with only instance `0`; changing the solver seed does not change
the function. No data download or `--instance-source` flag is needed.
`--epistasis` does not affect either function.

LeadingOnes returns the length of the prefix matching the target, equivalent
to `n - DiscreteFunction('leadingones', 2)(x)` in Nevergrad.

Jump uses `m = floor(n/4)` and `o = sum(x[i] == t[i])`. Fitness is `o` when
`o <= n-m` or `o == n`, and `n-m-o` otherwise. This equals
`n-m-DiscreteFunction('jump', 2)(x)`, including negative fitness in the valley.
For `n=128`, the local optimum is 96 and the global optimum is 128, with
jump size 32. This is Nevergrad's variant, not a configurable Jump-k.

Reference: [Nevergrad DiscreteFunction source](https://github.com/facebookresearch/nevergrad/blob/main/nevergrad/functions/corefuncs.py).
Tests enumerate all binary strings at n=8 against the installed Nevergrad.

```powershell
python -u main.py --problem leadingones --n 128 --budget 10000 --device cuda:0 --seed 0
python -u main.py --problem jump --n 128 --budget 10000 --device cuda:0 --seed 0
python -u baseline/main_nevergrad.py --algorithm RLSOnePlusOne --problem leadingones --n 128 --budget 10000 --seed 0
python -u baseline/main_nevergrad.py --algorithm DoubleFastGADiscreteOnePlusOne --problem jump --n 128 --budget 10000 --seed 0
```

The shared Nevergrad and PBIL/MIMIC/BOA runners use exactly the same evaluator
and maximize convention (optimizers minimizing loss receive negative fitness).
The native RL-EDA runner retains its existing problem interface.

Metrics/summary include `optimal_fitness`, `optimum_reached`, and
`first_optimum_fe` (null until success). Runs still consume the requested budget.
Summarize success rate across seeds and FE to first success alongside best
fitness; failures remain censored at budget, not successes at budget.
