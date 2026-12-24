# Mutation teacher for classifier CT-NLL

The `sequential-ct-nll`, `icon-c` and `icon-g` algorithms can use a teacher
panel made by mutating the **current evaluated population**. Set
`--teacher-prior mutation`; the matching `--teacher-proposal mutation` is
selected automatically. Both options must match if given explicitly.

Each of the `--teacher-candidates` draws first picks one of the evaluated
solutions uniformly. Each variable is then redrawn from its valid uniform
action set with probability `--teacher-mutation-eps`. When omitted, the default
is `min(0.075, 4.8 / sum_j(1-1/d_j))`, where d_j is the number of valid actions
of variable j. This caps the expected Hamming change per candidate at 4.8;
it is not a cap on any individual sampled distance. Binary QUBO128/NK128
and NAS-Bench-101 resolve to 0.075. Larger encodings automatically use a
smaller probability. An explicit flag overrides the rule. A
redraw can return the original value. This works for binary and mixed
categorical encodings. Repeated source solutions and repeated teacher
encodings remain in the panel. Teacher candidates use no objective calls.

For each evaluated anchor `x_i`, the pairwise classifier scores every panel
candidate `x'_m`. When `--teacher-score-transform exponential`, the teacher
weight is proportional to `exp(beta * c(x'_m,x_i))` and normalized across the
panel **for that anchor**. The mutation mixture is both proposal and prior,
so its density cancels; the code does not multiply by policy likelihood.
NLL endpoint sampling and all actor losses retain their existing behavior.

## ICON-G: global normalization

Use `--algorithm icon-g` for the pairwise shared-panel ablation.
With `a[i,j] = exp(beta * C(x[j], y[i]))`, normalize over all B*M pairs:
`W = softmax((beta*C).flatten()).reshape(B,M)`. The endpoint distribution is
`v[j] = W[:,j].sum()`. Each update draws B*K endpoints iid with replacement
from v, preserving duplicate panel draws and endpoint multiplicity. The trainer
stores v repeated B times so its existing B-by-K sampler and NLL reductions
remain unchanged. This is exponential -> average -> normalize.

Fresh PPO, its coefficients, prefix KL, panel generation, classifier fitting,
and update counts are unchanged. Only teacher normalization changes. This
constructs the no-log learning target; it does not claim that the combined
PPO/NLL update exactly optimizes the linear surrogate objective.

ICON-G requires a pairwise classifier, shared panel,
exponential scores, zero classifier probability floor, matching prior/proposal
and prior temperature 1. The mutation setup satisfies these assumptions.
The margin schedule remains independently selectable, including positive and zero.

Metrics include `teacher_reference_mass_min/max/ess` before marginalization;
`teacher_weight_ess` and `teacher_max_weight` describe the candidate marginal.
`teacher_selected_score_mean` still averages raw probabilities over uniformly
weighted references, not references sampled according to global row mass.
Config/metadata identify ICON-G; main benchmark plots include both variants.
Use `--ablation normalization` to compare ICON-C with ICON-G.

```powershell
python -u main.py --algorithm icon-g --teacher-prior mutation --teacher-proposal mutation --teacher-mutation-eps 0.075 --classifier-min-distance 0 --margin-mode positive --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --dedup-evaluations off --device cuda:0 --seed 0
```

Set `--teacher-mutation-scope own-anchor` to restrict each anchor to the
candidates mutated from that same anchor. The total panel size stays
`--teacher-candidates`; candidates are allocated as evenly as possible, with
at least one per anchor. The classifier still computes the panel score matrix,
but weights for other anchors' candidates are exactly zero. The default
`shared` scope lets every anchor choose from the entire panel. This scope
works with both mutation modes and both training algorithms. It requires
`--teacher-candidates` to be at least `--batch-size`. The min/max candidate
counts per anchor are recorded in the metrics.

`--classifier-min-distance 6` gives pairs with Hamming distance below six
a negative supervised label, even when their fitness improves. The
classifier also receives the normalized distance as an input. This is a
learned penalty, not a hard filter of teacher candidates: classifier
probabilities remain positive and every panel draw stays eligible for
weighted sampling. Set `--classifier-distance-mode label` explicitly if
comparing against `train-filter` experiments.

Training phases:

- `sequential-ct-nll`: evaluate the fresh batch, update with PPO, draw the
  mutation panel from that batch, then update with classifier teacher NLL
  and the existing post-PPO prefix KL.
- `icon-c`: evaluate the fresh batch, draw the mutation panel,
  then update with fresh PPO + teacher NLL + fresh-prefix KL in each step.

The classifier is fitted on previous evaluated populations before the actor
update. The current population enters classifier history afterward. The
metrics `teacher_mutation_source_unique`, `teacher_mutation_changed_fraction`
and `teacher_mutation_hamming_mean` describe the generated panel. Only the
fresh population contributes FE. Use `--no-teacher-audit` for FE-matched
comparisons; audits otherwise make additional objective calls outside the
training FE counter.

The two modes use different numbers of Adam updates when sequential PPO and
NLL epochs are both 50: sequential performs 100 updates per active round,
while simultaneous performs 50. Report runtime and update counts alongside
best-so-far when comparing them.
