# Upstream provenance

Source: https://github.com/csiro-funml/variationalsearch/tree/ICLR

Tag: `ICLR` (tag object `b3294bb6bb734d5bce1d453c8d7d72e292ca74ba`).
Commit: `e88b9398b034193b2d24dd0526db8146fb75a2bf`.
Paper: https://arxiv.org/abs/2409.06142 (ICLR 2025).
License: Apache-2.0, retained as `upstream/LICENSE.txt`.

The checkout was cloned from the tag, then reduced to the eight core modules,
package initializer, README, pyproject and license. Protein data, experiment
scripts, notebooks, models and nested Git metadata are omitted. This is vendored
source tracked by ICON, rather than an embedded Git repository.

Changes to upstream: `generation.py` and `utils.py` add an ImportError fallback
for `itertools.batched` on Python 3.10/3.11. `generation.py`, `proposals.py`, and
`surrogates.py` import a compatibility subclass of BoTorch's stopping criterion
to bridge its historical `.evaluate(fvals)` and current callable API. Algorithm
bodies are unchanged.
The adapter loads the vendored package under its original `vsd` import name.
It never imports `solvers.py`, so poli and poli-baselines are unnecessary.

This baseline uses ICON's per-variable AR architecture in place of the protein
proposal. It is an adaptation of VSD to these benchmarks, not a reproduction of
the paper's protein experiments. Step limits are exposed independently of ICON
PPO epochs; upstream exponential moving-average stopping remains enabled.
