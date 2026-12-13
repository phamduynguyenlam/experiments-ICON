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

Set `--teacher-mutation-mode fixed-six` to select exactly six distinct
positions uniformly without replacement per candidate, then redraw their
values from the valid uniform action sets. The default `bernoulli` mode
keeps the epsilon rule. `--teacher-mutation-eps` has no effect in fixed-six
mode and is omitted from its effective configuration; custom epsilon values
are rejected in this mode. The source remains the current evaluated batch.
The six selected positions may keep their original values after redraw:
binary candidates change three variables on average. The metric
`teacher_mutation_selected_positions=6` records the number selected;
`teacher_mutation_hamming_mean` records the number actually changed.

For each evaluated anchor `x_i`, the pairwise classifier scores every panel
candidate `x'_m`. When `--teacher-score-transform exponential`, the teacher
weight is proportional to `exp(beta * c(x'_m,x_i))` and normalized across the
panel **for that anchor**. The mutation mixture is both proposal and prior,
so its density cancels; the code does not multiply by policy likelihood.
NLL endpoint sampling and all actor losses retain their existing behavior.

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
