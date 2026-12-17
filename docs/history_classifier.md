# Classifier targets

`--classifier-type pairwise` keeps the improvement-conditioned comparison
`P(f(candidate)>f(anchor)+margin | candidate,anchor)`.

Two absolute-threshold ablations are available for `classifier-ct-nll`,
`teacher-nll` and `sequential-ct-nll` with classifier teacher:

* `--classifier-type history-max`: `P(f(candidate)>=max(history fitness))`.
* `--classifier-type history-mean`: `P(f(candidate)>=mean(history fitness))`.
* `--classifier-type batch-mean`: `P(f(candidate)>mean(current evaluated batch fitness))`.

History contains previously evaluated observations only; the current batch is
added after actor update. `batch-mean` uses the fitness of the current evaluated
batch for its threshold, while classifier fitting still uses only prior rounds.
Thresholds are computed once before classifier fitting and remain fixed during
all actor epochs.
The existing threshold-conditioned MLP is reused, without an anchor input.
Training and validation examples use the same frozen threshold and inclusive
comparison, including the optional independent teacher audit. History modes use
inclusive comparison; `batch-mean` uses strict `>`.

The history implementation preserves one observation per solution on deterministic
benchmarks and all observations on stochastic NAS. Both training and validation
history fitness enter the threshold statistic; solution-key splits still prevent
the classifier fitting validation solutions. Normalization remains frozen after
warmup, and the classifier/optimizer continue training across rounds.

These modes resolve margin mode to zero and margin schedule to fixed. Additional
`transfer-delta`, rank signal, pair distance filters and pair-only acquisition
objectives are rejected. Max threshold can have very few positives; ties at the
maximum are positive. There is no automatic relaxation or class rebalancing.

Mutation prior/proposal and the existing shared or own-anchor candidate panels
remain supported. In a shared panel, these classifiers produce the same score
row for every anchor. The prior and sampling ownership can still depend on anchors.
PPO, NLL, KL, candidate generation and FE accounting retain their existing rules.
Config and metadata record classifier type/target; TRAIN metrics include
`transfer_threshold_min/mean/max` and classifier accuracy/BCE. Standard comparison
plots continue selecting only the pairwise ICON runs, avoiding mixed ablations.
