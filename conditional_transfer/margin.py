"""Shared signed margin and frozen warmup-range scaling for classifiers."""
def signed_margin(config, positive, past_fe):
    if config.margin_mode=='zero':
        return 0.
    if config.margin_mode=='negative-after-fe' and past_fe>=config.margin_negative_start_fe:
        return -positive
    return positive

def warmup_range_margin(config, past_fe, warmup_fe, low, high):
    """Frozen historical range; strictly positive by default, including degenerate ranges."""
    progress = min(1.,max(0.,(past_fe-warmup_fe)/max(1,config.budget-warmup_fe)))
    fraction = config.margin_end_fraction+(config.margin_start_fraction-config.margin_end_fraction)*(1-progress)
    span = 0. if low is None else max(0.,high-low)
    return max(config.margin_floor,fraction*span) if past_fe>=warmup_fe else config.margin_floor
