# Auxiliary CT-NLL with a quality-constrained H2 proposal

Run with `python -m auxiliary_transfer`. This add-on uses two independent fixed-order autoregressive policies with the existing per-variable MLP architecture. The main policy `q` alone generates evaluated solutions. Each attempted solution, including a duplicate, costs one FE. Anchors and all auxiliary panels are unevaluated.

The pairwise classifier is fit on evaluated solutions from **previous rounds**. After warmup, the auxiliary policy `p` learns from classifier utility

\[
u_r(y)=|A|^{-1}\sum_{a\in A}c_r(y,a),\qquad A\sim q_r,
\]

where anchors are sampled independently of the evaluated batch. `p` minimizes the quality-constrained collision-entropy surrogate

\[
\frac{a_H}{n}\log\frac1M\sum_{y\sim p_b}
\exp(2\log p(y)-\log p_b(y))
+\nu_r\left(\kappa_r-\frac1M\sum_{y\sim p_b}
\exp(\log p(y)-\log p_b(y))u_r(y)\right)
+\lambda_p\widehat{\mathrm{KL}}(p_{\rm round}\|p).
\]

The frozen proposal `p_b` refreshes every `--aux-refresh-every` accepted steps. A separate frozen `p_round` supplies prefix KL references throughout the round. If post-step prefix KL exceeds `--aux-max-prefix-kl`, importance ESS falls below `--aux-min-is-ess-fraction`, or a value becomes nonfinite, the tentative model and Adam update are rolled back and the auxiliary phase stops for that round. The dual is updated once with a fresh `p` validation sample. The collision estimator and its log have finite-panel bias; the holdout estimate is logged separately.

Next, a **new** panel from `p_after` defines weights

\[
W_{am}=\operatorname{softmax}_m(\beta c_r(Y_m,A_a)),
\quad \bar W_m=|A|^{-1}\sum_a W_{am}.
\]

The main policy trains on full weighted-panel NLL plus forward prefix KL on the evaluated `q_r` batch:

\[
L_q=-\frac1n\sum_m\bar W_m\log q(Y_m)
+\lambda_q\widehat{\mathrm{KL}}(q_r\|q).
\]

The teacher panel retains repeated draws. It uses no archive candidate and no direct fitness from unevaluated anchors or panels. `q` uses PPO only during classifier warmup or a classifier fallback. `--ppo-epochs` controls warmup PPO steps; `--sequential-nll-epochs` controls main-phase `q` steps. The default main phase has 20 auxiliary and 50 main Adam steps, so it has more compute than a 50-step baseline.

The implementation requires `--latent-dim 0`, fixed natural order, `--cross-training none`, a pairwise fitness classifier, no Hamming label gate, and `--dedup-evaluations off`. It supports the repository's binary and mixed categorical action sizes. Classifier warmup defaults to 200 FE. Checkpoint resume uses `--resume` and preserves both policies, optimizers, the dual, classifier history, and round RNG state. Existing ICON checkpoint formats are unaffected.

Small verification:

```powershell
python -m pytest tests/test_auxiliary_transfer_estimators.py tests/test_auxiliary_transfer.py -q
```

QUBO128 instance 1, seed 0 pilot (5,000 FE):

```powershell
python -u -m auxiliary_transfer --problem qubo --n 128 --epistasis 5 --instance 1 --budget 5000 --batch-size 10 --hidden 20 --layers 1 --ppo-epochs 50 --sequential-nll-epochs 50 --aux-steps 20 --aux-samples 256 --aux-refresh-every 5 --teacher-candidates 128 --device cuda:0 --seed 0
```

For the full benchmark protocol, set `--budget 10000`, then use matched seeds 0–4 and instances 1–5; report best at 1k, 2k, 5k, and 10k FE, raw duplicate rate, auxiliary quality/H2 validation, and wall time. Use `--aux-h2-coef 0` to ablate H2 without changing the two-policy pipeline.
