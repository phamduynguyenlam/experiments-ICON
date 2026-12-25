# Ehrlich benchmark

Both ICON and Nevergrad use `poli-core==1.3.1` EhrlichBlackBox, the ordinary Poli implementation, **not** EhrlichHoloBlackBox / the original holo implementation. Install with `python -m pip install ".[ehrlich]"` (Python 3.11 recommended because Poli requires NumPy <2).

Encoding: n categorical variables with the 20-amino-acid Poli alphabet. `--instance` is the landscape generation seed; the optimizer `--seed` is independent. Defaults: motif length 4, two motifs, quantization equal to motif length. Change with `--ehrlich-motif-length` and `--ehrlich-n-motifs`. Require n >= motif length times number of motifs. The evaluator preserves raw maximizing scores, including -inf for infeasible sequences. No additional oracle calls initialize the optimizer. Motifs and feasibility data stay inside the evaluator; metadata records a fingerprint and dependency version.

ICON requires rank reward and pairwise classifier. Infeasible/infeasible pairs are excluded, finite/infeasible pairs retained. Warmup range and classifier scale use finite observations. All-infeasible histories skip classifier fitting. Raw fitness stays in CSV/text; nonfinite JSON metrics are null (never an artificial finite penalty). Initial best solution is defined even if the first batch is all infeasible.

```powershell
python -u main.py --algorithm icon-c --problem ehrlich --n 15 --instance 0 --budget 10000 --hidden 20 --layers 1 --device cuda:0 --seed 0
python -u baseline/main_nevergrad.py --algorithm NGOpt --problem ehrlich --n 15 --instance 0 --budget 10000 --seed 0
```

The constrained alphabet can give very few feasible uniform samples, especially at long sequence lengths. This is a property of the task; the adapter does not repair or discard evaluated sequences.

Source: https://github.com/MachineLearningLifeScience/poli ; Stanton et al., Closed-Form Test Functions for Biophysical Sequence Optimization Algorithms (2024).
