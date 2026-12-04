import pandas as pd

from qubes_ai.common import locate_on_or_after

NAN = float("nan")


def episodic_pivot_features(df: pd.DataFrame, pattern_start_date: str) -> dict:
    """Gap-up event features, computed at the gap day (pattern_start_date) using only
    data known before that day."""
    i = locate_on_or_after(df, pattern_start_date)
    if i is None or i == 0:
        return {}

    prior_close = df.loc[i - 1, "close"]
    gap_pct = (df.loc[i, "open"] - prior_close) / prior_close * 100

    vol_window = df.loc[max(0, i - 50) : i - 1, "volume"]
    avg_volume_50 = vol_window.mean() if len(vol_window) > 0 else NAN
    rel_volume = df.loc[i, "volume"] / avg_volume_50 if avg_volume_50 else NAN

    def prior_move_pct(trading_days: int) -> float:
        j = i - 1 - trading_days
        if j < 0:
            return NAN
        base = df.loc[j, "close"]
        return (prior_close / base - 1) * 100

    return {
        "gap_pct": gap_pct,
        "rel_volume": rel_volume,
        "prior_move_3m_pct": prior_move_pct(63),
        "prior_move_6m_pct": prior_move_pct(126),
    }


def parabolic_features(df: pd.DataFrame, pattern_start_date: str) -> dict:
    """Walks forward from pattern_start_date counting the consecutive up-day streak and
    the cumulative move over that streak. No end date needed - the streak ends itself
    at the first non-up day."""
    i = locate_on_or_after(df, pattern_start_date)
    if i is None or i == 0:
        return {}

    base_close = df.loc[i - 1, "close"]
    j = i
    while j < len(df) and df.loc[j, "close"] > df.loc[j - 1, "close"]:
        j += 1
    last_up_idx = j - 1
    consecutive_up_days = last_up_idx - i + 1
    move_pct = (df.loc[last_up_idx, "close"] / base_close - 1) * 100 if consecutive_up_days > 0 else NAN

    return {
        "consecutive_up_days": consecutive_up_days,
        "streak_move_pct": move_pct,
    }


def high_tight_flag_features(df: pd.DataFrame, pattern_start_date: str) -> dict:
    """Rough pole-strength check over 4/8 week windows from pattern_start_date. The
    flag shape and exact entry timing are left for vision confirmation."""
    i = locate_on_or_after(df, pattern_start_date)
    if i is None or i == 0:
        return {}

    base_close = df.loc[i - 1, "close"]
    start_ts = pd.Timestamp(pattern_start_date)

    def move_within(weeks: int) -> float:
        end_ts = start_ts + pd.Timedelta(weeks=weeks)
        window = df[(df["time"] >= start_ts) & (df["time"] <= end_ts)]
        if window.empty:
            return NAN
        return (window["high"].max() / base_close - 1) * 100

    return {
        "pole_move_pct_4wk": move_within(4),
        "pole_move_pct_8wk": move_within(8),
    }


def cup_with_handle_features(
    df: pd.DataFrame, pattern_start_date: str, pattern_end_date: str | None
) -> dict:
    """Cup depth/duration and volume trend. Fully computed only when pattern_end_date
    (the breakout) is known; otherwise falls back to the last available bar."""
    i = locate_on_or_after(df, pattern_start_date)
    if i is None:
        return {}

    cup_high = df.loc[i, "high"]
    start_ts = pd.Timestamp(pattern_start_date)
    end_ts = pd.Timestamp(pattern_end_date) if pattern_end_date else df["time"].max()

    window = df[(df["time"] >= start_ts) & (df["time"] <= end_ts)]
    if window.empty:
        return {}

    cup_low = window["low"].min()
    cup_low_date = window.loc[window["low"].idxmin(), "time"]
    cup_depth_pct = (cup_high - cup_low) / cup_high * 100

    duration_days = (end_ts - start_ts).days
    decline_days = (cup_low_date - start_ts).days
    recovery_days = duration_days - decline_days

    first_half = window[window["time"] <= cup_low_date]
    second_half = window[window["time"] > cup_low_date]
    volume_declining_into_low = (
        bool(first_half["volume"].mean() > second_half["volume"].mean())
        if len(first_half) > 0 and len(second_half) > 0
        else None
    )

    return {
        "cup_depth_pct": cup_depth_pct,
        "cup_duration_weeks": duration_days / 7,
        "cup_decline_weeks": decline_days / 7,
        "cup_recovery_weeks": recovery_days / 7,
        "cup_volume_declining_into_low": volume_declining_into_low,
    }


PATTERN_FEATURE_FUNCS = {
    "episodic_pivot": lambda df, start, end: episodic_pivot_features(df, start),
    "parabolic": lambda df, start, end: parabolic_features(df, start),
    "high_tight_flag": lambda df, start, end: high_tight_flag_features(df, start),
    "cup_with_handle": lambda df, start, end: cup_with_handle_features(df, start, end),
}


def compute_pattern_features(
    df: pd.DataFrame, pattern_type: str, pattern_start_date: str, pattern_end_date: str | None
) -> dict:
    func = PATTERN_FEATURE_FUNCS.get(pattern_type)
    if func is None:
        raise ValueError(
            f"unknown pattern_type '{pattern_type}', expected one of {list(PATTERN_FEATURE_FUNCS)}"
        )
    return func(df, pattern_start_date, pattern_end_date)
