# General categorical sampling optimization

Baseline: shared-policy implementation at ade4d9326 (including its CUDA Graph backend),
not the slower legacy sampler before the first optimization.

Changes in utils/continuous_policy.py:
- For sampling, softmax only the valid K categories rather than masked log_softmax,
  exp and repeated mask reductions. Apply the same uniform probability mixture.
- Use only K-1 CDF boundaries; rounding tails always map to the last valid category.
- Mixed-cardinality coordinates with two actions use the existing sigmoid branch,
  including when other coordinates have 3/5/8 actions.
- Homogeneous categorical likelihoods skip all-true mask indexing and reductions.
  Normalized log-probabilities and gradients remain equivalent to the masked reference.

Parameter names/counts, architecture, objective, variable order, optimizer settings,
step counts, samples per update and FE accounting are unchanged. Sampling log-probability
outputs use the stable log-domain path when requested; public validation remains.
No research logs were changed. Same-seed trajectories may differ at rounding boundaries;
distributional equivalence rather than bitwise historical samples is the contract.

## Validation

195 relevant tests passed on CPU/CUDA: normalized conditional/joint probabilities,
all parameter gradients, optimizer update, n=128/256 binary/ternary, K=5, NAS mixed,
small joint-frequency enumeration, hidden layers 0/1/2, mixture 0/.01, invalid categories,
CUDA Graph fresh RNG/current parameters, generator replay, output lifetime and copying.
Added direct gradient comparisons to the previous masked categorical logit formula,
K=8, extreme logits and exact uniform boundary inputs. Real VSD NK3 CUDA smoke completed
120 FE with exact objective accounting; its temporary artifacts were removed.

## Paired runtime measurements

RTX 5070 Ti; hardware/PyTorch/CUDA versions in categorical_optimization.json.
Five repetitions, medians, warmup, synchronized wall clock. Before/after order alternates
within each pair. Research VSD jobs were running on the same GPU during measurements;
these are contention-sensitive measurements, not controlled whole-run timing promises.
The full 22-case report includes eager sampling, CUDA Graph replay and search workload.
The latter is a REINFORCE forward/backward/Adam workload with a simple detached reward,
not a complete VSD run with CPE and oracle evaluation.

Selected results, batch=128, uniform mixture=0, milliseconds:

| n | Domain | Sampling before | Sampling after | Search workload before | Search workload after |
|---:|---|---:|---:|---:|---:|
| 128 | 3 categories | 6.032 | 6.539 | 12.056 | 9.730 |
| 128 | 5 categories | 8.076 | 6.524 | 13.303 | 9.017 |
| 256 | 3 categories | 15.443 | 11.029 | 17.615 | 13.106 |
| 256 | 5 categories | 17.142 | 13.606 | 21.526 | 15.644 |
| 26 | NAS mixed | 1.948 | 1.442 | 6.702 | 7.539 |
| 128 | 8 categories | 5.982 | 5.078 | 8.515 | 7.187 |

Most cases improve, but the ternary n=128/batch=128 graph-only measurement and the
NAS mixed batch=128 search workload did not improve in this measurement. Full data is
retained instead of hiding these cases. No 10,000-FE optimization run was launched to
claim a whole-run runtime or quality change.

Reproduce (prefer an otherwise idle GPU):

```powershell
python scripts/benchmark_categorical_sampling.py --baseline-ref ade4d9326 --repeats 5
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest tests/test_categorical_sampling_optimization.py tests/test_ar_optimization.py tests/test_fast_sampler.py tests/test_vsd.py tests/test_refactor_scope.py -q -p no:cacheprovider
```
