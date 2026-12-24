# ICON command line

Use `python -u main.py --help` for the available arguments.

Training writes logs, CSV metrics and summaries. It does not save checkpoints
or support resume.

| Option | Purpose |
| --- | --- |
| `--algorithm teacher-nll` | Sampled classifier endpoints and prefix KL |
| `--algorithm icon-c` (default), `icon-g` | Fresh PPO, exponential classifier endpoint NLL and one fresh-prefix KL |
| `--algorithm sequential-ct-nll` | PPO phase, then a separate NLL phase using a post-PPO candidate panel |
| `--algorithm acquisition-ppo\|acquisition-nll` | Evaluate one classifier-teacher endpoint per unevaluated anchor, then train on those endpoints only; see [acquisition.md](acquisition.md) |
| `--acquisition-warmup-update skip\|train` | Generator update on uniformly selected warmup endpoints (default skip) |
| `--dedup-evaluations off\|archive\|reuse` | `archive`: never evaluate a solution already in the run's archive or repeated in the batch; `reuse`: the same, and archived proposals also join the update with their stored fitness; see below. Default `off` |
| `--dedup-block-size`, `--dedup-max-blocks` | Replacement draws from the behavior per block (default 128) and blocks per round (default 4) |
| `--sequential-teacher classifier\|empirical` | Weight post-PPO candidates by classifier or exact known-fitness indicator |
| `--sequential-nll-epochs` | NLL-phase optimizer updates (default 20) |
| `--sequential-kl-samples` | Fixed post-PPO samples used for prefix-KL regularization in the NLL phase (default 10) |
| `--teacher-prior-temperature` | Sequential teacher target `(q_new * score)^tau`, `tau` in (0, 1]; default 1 keeps the untempered target |
| `--ppo-kl-coef` | KL coefficient for PPO/teacher regularization and sequential NLL |
| `--margin-mode positive\|zero\|negative-after-fe` | Defaults to `positive` with the warmup-range schedule. Use `zero` for pairwise labels `f(candidate)>f(anchor)`; negative mode starts at `--margin-negative-start-fe` (default 2000). |
| `--classifier-type threshold\|pairwise` | Classifier inputs for teacher NLL |
| `--classifier-pair-sampling history\|mixed-recent` | Default `history` keeps existing sampling. `mixed-recent` uses equal quotas: uniformly drawn history pairs conditioned on Hamming >= the fixed minimum distance, and pairs from the latest `--classifier-recent-window 1000` evaluated observations conditioned on Hamming > 0. If no distance is supplied, this mode starts at 7. Requires pairwise fitness train-filter and an even classifier batch size. Both endpoints of recent pairs come from the recent window; repeated evaluated observations retain their multiplicity. Training and validation are sampled separately within their solution-key splits. |
| `--classifier-min-distance D` | Initial pairwise Hamming distance. Default `0`: no Hamming filtering of classifier pairs. With positive D and `label` mode, close improvements become negative labels; with `train-filter`, close pairs are excluded from classifier training and validation. |
| `--classifier-distance-schedule stall-increment` | Optional scheduler for `icon-c`: start at `D=6`, add 1 after each `--classifier-distance-stall-rounds 50` consecutive evaluated populations without a new best, capped at `n`. A best improvement resets the round counter but keeps the current D. Each population counts as one round even if the final batch is smaller than 10. The current D and counters are logged. Without this flag, ICON keeps `D=0` fixed by default. |
| `--classifier-distance-schedule adaptive` | Pairwise classifier only, with `--classifier-min-distance 0` (default `fixed`): choose D each population as `D_t = min(D_max, D_fe + stall_level * D_step)`, with `D_fe = floor(fe_fraction * n * FE/budget)`, `D_step = max(1, round(step_fraction * n))` and `D_max = max(1, round(max_fraction * n))`. `stall_level` rises by one for every `--classifier-distance-stall-fe` FE (default 300) without a new best, counted from the last improvement or the last raise, and returns to 0 on a new best. D starts at 0, so close improvements pull the policy toward the modes; when the search stalls, only distant improvements count. The pair head receives the normalized Hamming distance and `D_t/n`. The defaults are `--classifier-distance-step-fraction 0.02`, `--classifier-distance-max-fraction 0.25` and `--classifier-distance-fe-fraction 0.02`; for n=128 this gives `D_step`=3, `D_max`=32 and a ramp to 2. `metrics.csv` adds `transfer_classifier_min_distance`, `_stall_level`, `_distance_from_fe` and `_fe_since_improvement` |
| `--teacher-prior behavior\|uniform` | Target prior |
| `--teacher-proposal behavior\|uniform\|mixture` | Source of the frozen panel |
| `--teacher-score-transform identity\|power\|exponential` | Transform of classifier probability |
| `--classifier-distance-mode label\|train-filter` | Default `train-filter` for the `icon-c` stall scheduler, otherwise `label`. `train-filter` keeps only pairs at the current D or greater in supervised training and validation; labels remain strictly `f(candidate)>f(anchor)+tau`. No distance gate is applied to classifier inference or audit labels. |
| `--teacher-score-power` | Exponent for power and beta for exponential |
| `--teacher-prob-floor` | Additive classifier smoothing mass |
| `--transfer-samples` | Endpoints per eligible anchor, with replacement |
| `--teacher-warmup-actor fresh-ppo\|skip` | Action before a valid classifier teacher is available |
| `--fresh-ppo-coef`, `--replay-coef` | Independent coefficients for fresh PPO actor and endpoint NLL. With fresh PPO coefficient 0, advantage/ratio/clipping computation is skipped, including during warmup. The shared fresh-prefix KL remains for NLL updates; ratio/clip diagnostics are blank when PPO is off. |

For `icon-c --replay-coef 0`, the trainer runs fresh PPO and its
prefix KL directly. It skips classifier construction and fitting, candidate
sampling, teacher scoring, audit evaluation and endpoint NLL computation.
| `--classifier-distance-panel-quantile q` | Needs a minimum distance (`--classifier-min-distance` or adaptive). Caps D at the floor of the q-quantile of candidate-anchor Hamming distances on the latest teacher panel, so D never exceeds what the panel can reach. The pair head then also receives `D/n`. `metrics.csv` adds `transfer_classifier_scheduled_distance` and `transfer_classifier_panel_distance_cap` |
| `--teacher-best-neighbors` | sequential-ct-nll pairwise classifier teacher: append all unevaluated Hamming-1 neighbours of the best solution (every alternative category per variable) to the teacher panel |
| `--debug` | Enable detailed component timing; disabled by default |

## Evaluation deduplication

`--dedup-evaluations archive` works with every algorithm. The strategy keeps
the keys of all evaluated solutions in memory. Before evaluation,
any row that repeats an archived solution or an earlier row of the same batch
is replaced by the next fresh behavior draw that is new in both senses, so a
replaced row is a behavior sample restricted to novel solutions. Draws come in
blocks of `--dedup-block-size`; after `--dedup-max-blocks` blocks any row still
duplicated is evaluated unchanged (`dedup_remaining`). PPO ratios and KL still
use the unrestricted behavior. Acquisition algorithms additionally mask the
panel: each anchor samples its teacher only over unevaluated candidates not
already picked by an earlier anchor in the round; anchors with no remaining mass
take the behavior fallback, which is then deduplicated the same way.
Columns `dedup_archive_size`, `dedup_duplicates_initial`, `dedup_replaced`,
`dedup_remaining` and `dedup_extra_draws` report each round. For stochastic
objectives such as NAS-Bench-101 the flag also prevents re-measuring a
solution. With the default `off`, configurations, run tags and results are
unchanged.

`--dedup-evaluations reuse` evaluates exactly like `archive`, so each round
still spends `batch_size` FE on new solutions. In addition, every proposal the
behavior made that is already in the archive (and was replaced for
evaluation) is appended to the generator update with its first measured
fitness, at no FE cost; each occurrence is kept, so the update sees what the
unrestricted behavior proposed. Rank rewards, PPO ratios, KL and teacher anchors
use the augmented batch. The classifier history and margin schedule
archive still receive only the evaluated rows. For acquisition algorithms the
unrestricted teacher selection is drawn first (as without dedup) and its
archived picks are reused; the evaluated picks come from the masked teacher on
an independent random stream. The archive fitness remains in memory during the run.
Columns `dedup_reused` and `dedup_reused_reward_mean` report each round.

Target and proposal both default to behavior. The mixture proposal uses
`--teacher-uniform-prob` at the whole-solution level. This setting is
independent of the categorical policy's `--ppo-uniform-mix`.
For `sequential-ct-nll`, the default exponential teacher score power is 5;
other algorithms retain their existing default of 10.


Margin defaults: classifiers use a frozen warmup fitness range with a strictly
positive schedule from 0.05 to 0.01 of that range. `--margin-mode zero` disables
that margin; `negative-after-fe` switches its sign at the configured FE.
`--classifier-margin-schedule warmup-range|fixed` selects the classifier schedule.
The sequential empirical indicator uses the same configured margin.

The positive floor applies to effective cutoffs as well. Explicit
`--margin-floor 0` allows zero-margin ablations. Start a new run to use the
current margin defaults.

For `acquisition-nll`, `--acquisition-nll-reference-size` (128) selects the top evaluated archive solutions used for fitness percentiles; `--acquisition-nll-beta` (10) controls normalized exponential NLL weights. These settings are independent of classifier teacher score settings.

## Disabling fresh PPO

`--fresh-ppo-coef 0` disables fresh actor PPO, including classifier warmup
and fallback and the sequential PPO phase. Warmup still evaluates samples
and fills classifier history. NLL keeps its own `--ppo-kl-coef` regularizer.
Threshold/rank classifiers and `--sequential-teacher empirical` remain supported.
Latent/cross-latent, learned kernels, and auxiliary/QACT add-ons are removed.
Use the original Git revision to reproduce runs that enabled those paths.

Legacy `--algorithm classifier-ct-nll` remains accepted: absent/reference
conditioning maps to ICON-C, global maps to ICON-G. Official names determine
normalization automatically; conflicting conditioning flags are rejected.
Marginal Conditioning cannot be launched. Its historical files remain intact
but are excluded from new plots and reports. New names contain the variant,
configuration hash, problem identity and timestamp; historical files are never
renamed. ICON-C uses blue (#1465b3); ICON-G uses sky blue (#0086c9). Both use solid lines.
Main comparisons match the completed ICON-G instance/seed pairs across all
methods when its sweep is partial; manifests record the exact shared pairs.
