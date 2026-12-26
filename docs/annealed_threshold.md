# Annealed-threshold ablation

Use `--classifier-type annealed-threshold` with ICON-C. The threshold classifier keeps its existing architecture and BCE loss. Labels use `fitness >= threshold`; no reference-specific margin is added.

Percentile defaults are `--classifier-percentile-start 0.5`, `--classifier-percentile-end 0.95`, and `--classifier-min-positives 1`. The schedule follows the exponential-in-log-percentile interpolation of VSD BudgetAnnealedThreshold, parameterized by FE after classifier warmup. Quantiles use all past evaluation observations (including repeats), with the mquantiles default interpolation (alpha=beta=0.4). Thresholds are nondecreasing, capped at the fitness of the requested positive order statistic. Unlike the upstream fallback, the cap uses the correct zero-based index for min-positives.

The classifier, threshold and teacher remain frozen during each actor round. Current-round observations enter history after the update. Warmup and PPO/NLL remain as configured. Logs include `transfer_threshold_min/mean/max` and `transfer_threshold_quantile`.

Plot with `--ablation conditioning`; its legend label is Annealed threshold. Existing batch-quantile runs remain supported.
