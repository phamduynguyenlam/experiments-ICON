"""Shared line formatting and conditional-transfer log fields."""


def progress_fields(row):
    """Keep the evaluation milestone and scores at the start of the line."""
    first = {key:row[key] for key in ('fe','best','mean_reward') if key in row}
    return {**first,**row}


def format_line(prefix, values):
    return prefix + " " + " ".join(f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                                    for key, value in values.items())
