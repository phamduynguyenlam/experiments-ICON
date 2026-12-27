# Annealed-threshold ablation

Use `--classifier-type annealed-threshold` with ICON-C. The threshold classifier keeps its existing architecture and BCE loss. Labels use `fitness >= threshold`; no reference-specific margin is added.

Percentile defaults are `--classifier-percentile-start 0.5`, `--classifier-percentile-end 0.95`, and `--classifier-min-positives 1`. The implementation matches the vendored VSD `BudgetAnnealedThreshold`: after warmup, the first call uses p0 and subsequent calls apply `p = p ** eta`, with eta calculated from the number of remaining population rounds. Quantiles use scipy mquantiles on all past evaluation observations (including repeats). The previous threshold is a lower bound before the upstream minimum-positive fallback. That fallback is preserved literally: if too few observations exceed or equal the threshold, use `descending_fitness[min_positives]`, including upstream's zero-based index convention. Warmup calls do not advance the schedule. This replaces the earlier FE interpolation and corrected cap; historical runs retain their original behavior.

The classifier, threshold and teacher remain frozen during each actor round. Current-round observations enter history after the update. Warmup and PPO/NLL remain as configured. Logs include `transfer_threshold_min/mean/max` and `transfer_threshold_quantile`.

Plot with `--ablation conditioning`; its legend label is Annealed threshold. Existing batch-quantile runs remain supported.
