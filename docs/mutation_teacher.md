# Mutation teacher for classifier CT-NLL

The `sequential-ct-nll` and `classifier-ct-nll` algorithms can use a teacher
panel made by mutating the **current evaluated population**. Set
`--teacher-prior mutation`; the matching `--teacher-proposal mutation` is
selected automatically. Both options must match if given explicitly.

Each of the `--teacher-candidates` draws first picks one of the evaluated
solutions uniformly. Each variable is then redrawn from its valid uniform
action set with probability `--teacher-mutation-eps` (default `0.05`). A
redraw can return the original value. This works for binary and mixed
categorical encodings. Repeated source solutions and repeated teacher
encodings remain in the panel. Teacher candidates use no objective calls.

For each evaluated anchor `x_i`, the pairwise classifier scores every panel
candidate `x'_m`. When `--teacher-score-transform exponential`, the teacher
weight is proportional to `exp(beta * c(x'_m,x_i))` and normalized across the
panel **for that anchor**. The mutation mixture is both proposal and prior,
so its density cancels; the code does not multiply by policy likelihood.
NLL endpoint sampling and all actor losses retain their existing behavior.

## Marginal-improvement ablation

For `classifier-ct-nll`, `--teacher-conditioning marginal` averages pairwise
sigmoid probabilities across the current fresh batch before applying the
exponential transform. With B fresh references and candidate m, all teacher
rows use `softmax_m(beta * mean_i(c(candidate_m, reference_i)))`, including
the existing prior/proposal correction when they differ. References retain
draw multiplicity. B is the actual batch size, including a partial final batch.
The same classifier, candidate sampler and number of NLL endpoint draws are
used as in the default `--teacher-conditioning reference` mode. NLL still
resamples endpoints each Adam step. No extra fitness calls are added.

This mode requires the pairwise classifier, exponential scores, probability
floor zero and shared candidate scope. Set `--margin-mode zero` in both arms
to test strict improvement without an additional margin. With a positive
margin, both arms use that same margin-conditioned comparison.

Config and run naming distinguish marginal runs. Standard main-ICON plot
panels exclude them. The CSV records `teacher_reference_count` and
`teacher_marginal_score_mean/min/max`. `teacher_selected_score_mean` and
optional audit accuracy retain their per-reference classifier interpretation.

### No-log / global normalization ablation

Use `--teacher-conditioning global` for the pairwise shared-panel ablation.
With `a[i,j] = exp(beta * C(x[j], y[i]))`, normalize over all B*M pairs:
`W = softmax((beta*C).flatten()).reshape(B,M)`. The endpoint distribution is
`v[j] = W[:,j].sum()`. Each update draws B*K endpoints iid with replacement
from v, preserving duplicate panel draws and endpoint multiplicity. The trainer
stores v repeated B times so its existing B-by-K sampler and NLL reductions
remain unchanged. This is exponential -> average -> normalize, not the
average -> exponential -> normalize of marginal conditioning.

Fresh PPO, its coefficients, prefix KL, panel generation, classifier fitting,
and update counts are unchanged. Only teacher normalization changes. This
constructs the no-log learning target; it does not claim that the combined
PPO/NLL update exactly optimizes the linear surrogate objective.

Global mode requires classifier-ct-nll, a pairwise classifier, shared panel,
exponential scores, zero classifier probability floor, matching prior/proposal
and prior temperature 1. The mutation setup satisfies these assumptions.
The margin schedule remains independently selectable, including positive and zero.

Metrics include `teacher_reference_mass_min/max/ess` before marginalization;
`teacher_weight_ess` and `teacher_max_weight` describe the candidate marginal.
`teacher_selected_score_mean` still averages raw probabilities over uniformly
weighted references, not references sampled according to global row mass.
Config/metadata record global normalization; main ICON plots exclude these runs.
Use `--ablation normalization` to compare positive-margin ICON with global mode.

```powershell
python -u main.py --algorithm classifier-ct-nll --teacher-conditioning global --teacher-prior mutation --teacher-proposal mutation --teacher-mutation-eps 0.075 --classifier-min-distance 0 --margin-mode positive --problem qubo --n 128 --epistasis 5 --instance 1 --budget 10000 --dedup-evaluations off --device cuda:0 --seed 0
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
- `classifier-ct-nll`: evaluate the fresh batch, draw the mutation panel,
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
