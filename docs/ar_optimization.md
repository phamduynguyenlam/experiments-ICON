# Shared AR policy / VSD implementation optimization

Measured on NVIDIA RTX 5070 Ti, PyTorch 2.14.1+cu130, CUDA 13.0. CPU tests also run.
No research experiment logs were edited. Benchmarks are implementation measurements,
not new optimization-quality results.

## Changes

- Natural-order teacher forcing encodes each solution once, masks the original first-layer
  weights and uses one GEMM. Visibility and target embedding are folded into the bias.
  Arbitrary-mask/reference forward remains available. Original parameter names, counts,
  activations, architecture and state_dict are unchanged, including zero hidden layers.
- Sampling pre-generates B x n uniforms and uses inverse CDF (binary sigmoid specialization).
  It still conditions each variable on the prefix already generated. Mixed cardinalities
  clamp rounding tails to the last valid category. The old main sampler is sample_legacy;
  sample_reference and the optimized sample_eager remain available for comparison.
- Trainable CUDA policies reuse a sampling graph by shape/dtype/device/storage/mode.
  Biases and weight contributions are computed inside the graph and read live parameters.
  RNG stays outside capture, including explicit generators. Output copies protect callers
  and backward from the next replay. CPU and unsupported CUDA capture fall back to eager.
  Graph caches are excluded from copies/serialization; frozen, short-lived ICON behavior
  copies use eager sampling to avoid capture overhead every round.
- VSD uses trusted likelihoods only for its own validated samples, avoiding validity
  reductions that synchronize CUDA. Public input validation remains. Already-normalized
  categorical log probabilities are not normalized twice; joint sums remain float64.
- VSD skips final likelihood/acquisition only when its adapter requests no candidate
  scores. The upstream default still returns scores. CPE data/labels move to device once
  per fit; minibatch indices, labels, ordering, objective and stopping remain unchanged.
- Optimizer types, resets, step counts, gradients samples, budgets and mixed precision
  settings are unchanged. Adam/AdamW fused variants were benchmarked but are not enabled
  in production in this change; this avoids adding optimizer arithmetic changes to this
  equivalence-focused optimization.

## Benchmark protocol

Three repetitions, median synchronized wall time and CUDA-event time, with warmup.
JSON includes all 18 dimension/domain/batch cases, acquisition, log_prob, backward,
optimizer, CPE, full search-step, GPU memory, first-call capture overhead and optimizer
variants. It compares the pre-edit main implementation (not just the old reference) with
masked-GEMM + legacy sampling, optimized eager, and graph sampling. First-call graph
measurements include warmup/capture; steady-state latency amortizes capture. Profiler
Chrome traces include CPU dispatch and GPU activity. No per-step synchronization was
added to production training; synchronization is confined to profiling and graph setup.

Search-step wall times (ms; gradient batch equals the batch column):

| n | Domain | Batch | Before main | Optimized | Speedup |
|---:|---|---:|---:|---:|---:|
| 128 | 2 categories | 10 | 25.08 | 2.72 | 9.22x |
| 128 | 2 categories | 128 | 31.98 | 3.37 | 9.49x |
| 128 | 3 categories | 10 | 68.55 | 5.08 | 13.50x |
| 128 | 3 categories | 128 | 72.36 | 5.99 | 12.08x |
| 256 | 2 categories | 10 | 56.51 | 5.33 | 10.61x |
| 256 | 2 categories | 128 | 60.38 | 6.23 | 9.69x |
| 256 | 3 categories | 10 | 133.92 | 11.80 | 11.35x |
| 256 | 3 categories | 128 | 141.41 | 12.26 | 11.54x |
| 128 | 5 categories | 10 | 69.70 | 8.04 | 8.67x |
| 128 | 5 categories | 128 | 72.53 | 6.80 | 10.67x |
| 26 | NAS mixed | 10 | 15.65 | 2.42 | 6.46x |
| 26 | NAS mixed | 128 | 16.40 | 2.44 | 6.72x |

Short VSD end-to-end check: 200 FE (100 initial plus 10 rounds of batch 10), 50
search updates and 50 CPE updates per round, 128 gradient samples, uniform prior,
KL weight 0.1, early stopping disabled for search/CPE. Old policy on the same adapter:
14.89s; optimized: 2.69s (5.53x), including cold graph setup.
The policy-before comparison uses the same current adapter/CPE plumbing to isolate policy
cost. It is not a historical full-run replay. No 10,000-FE run was executed to certify
an absolute 7-10 minute target. RNG consumption changes, so seeded sample trajectories and
best fitness can differ; objective and conditional distributions do not change.

Teacher-forced forward is not uniformly faster at small batches because constructing
masked weights has fixed cost. The main end-to-end gain comes from sampling graph replay.
CUDA capture has a one-time overhead (recorded per case); results depend on hardware,
batch, cardinality, precision, GPU load and amortization.

## Validation

175 targeted tests passed: CPU/CUDA logits, joint likelihood, all parameter gradients,
one Adam update, binary and ternary n=128/256, K=5, 21 binary + 5 ternary,
zero/one/two hidden layers, mixture 0/.01, small n=3/4 enumeration/frequency tests,
valid categories, generator replay, fresh draws, new parameters after optimizer updates,
output lifetime across replay/backward, deepcopy, state_dict, and VSD FE accounting.
Real CUDA ICON smoke runs (QUBO and NK3, two populations) completed and their temporary
logs were removed. VSD smoke tests verify exact oracle accounting, partial batches,
prior modes and fixed/early stopping step counts.

Full-suite run: 458 passed, 4 failed. Failures concern catalog row count (146 vs 175),
an old test expecting behavior rather than mutation as ICON default, an old graph parser
expectation for bidirectional edges, and an old inactive-mutation default expectation.
These files/defaults were not changed by this optimization. These failures are reported,
not suppressed or repaired as unrelated changes.

Artifacts: ar_optimization_before.json, ar_optimization_after.json,
ar_optimization_before.trace.json, ar_optimization_after.trace.json,
vsd_optimization_end_to_end.json.

Reproduce:

```powershell
python scripts/benchmark_ar_training.py --out docs/ar_optimization_after.json --repeats 3 --profile
python scripts/benchmark_vsd_end_to_end.py
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest tests/test_ar_optimization.py tests/test_fast_sampler.py tests/test_vsd.py tests/test_refactor_scope.py -q -p no:cacheprovider
```
