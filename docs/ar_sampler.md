# Incremental autoregressive sampler

The fast sampler is enabled by default after the CPU/CUDA correctness checks
and all 16 configurations per device showed a median speedup. The committed
reports use hidden width 20, one layer, 5 timed draws and 2 warmup draws per
configuration. CUDA on the RTX 3050 Laptop GPU measured 2.86--3.40x for binary
and 1.52--2.17x for mixed domains. CPU (one thread) measured 1.74--17.83x across
the tested configurations. See the JSON reports for raw timings and environment.

`ContinuousARPolicy.sample_fast` uses the same per-variable MLP parameters,
natural variable order and conditional probabilities as `sample_reference`.
There are no new trainable parameters or persistent state-dict entries.
Visibility masks and variable indices are nonpersistent model buffers.

At each sampling call the sampler recomputes the first-layer contribution of
visibility, target-variable embeddings and bias. It allocates a one-hot prefix
once and updates only the newly sampled variable. The first layer reads only
the visible prefix; later MLP layers are unchanged. Binary draws use Bernoulli
with sigmoid of the two-logit difference and the same optional uniform mixture.
Mixed categorical draws use multinomial with the existing masked, mixed action
probabilities, without an additional softmax of normalized log probabilities.

All feature caches and draws are local to a sampling call. Nothing is reused
across VSD gradient steps, parameter updates or populations. Teacher-forced
likelihood and training retain their gradient path. ICON and the VSD AR adapter
both call this policy's common `sample` method.

Equivalence means conditional probabilities and gradients agree to floating
point tolerance, and both draw distributions match the enumerated joint on
small spaces. Splitting the first affine layer changes summation order slightly.
Bernoulli and multinomial consume RNG differently: identical seeds need not
produce identical trajectories to the old sampler. The reference method is
retained for comparisons and reproduction of old sampling behavior.

Run the CPU/CUDA correctness tests and synchronized benchmarks:

```powershell
python -m pytest -q -p no:cacheprovider tests/test_fast_sampler.py tests/test_vsd.py
python scripts/benchmark_ar_sampler.py --device cuda:0 --out docs/ar_sampler_cuda_benchmark.json
python scripts/benchmark_ar_sampler.py --device cpu --out docs/ar_sampler_cpu_benchmark.json
```

The benchmark covers n=128/256, batch=10/50/128/512 and binary/mixed domains.
Each method gets fresh samples on every call. CUDA is synchronized immediately
before and after each timed draw; measurement order alternates. Reports retain
individual measurements and median speedups, hardware, thread count and network
settings. Timings isolate sampling (without returning action log probabilities),
not end-to-end optimization. Measured speedups on one machine are not a runtime
guarantee for other hardware, layer widths or training workloads.
