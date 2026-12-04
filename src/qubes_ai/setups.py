import sys

import pandas as pd

from qubes_ai.data import fetch_ohlcv
from qubes_ai.outcomes import compute_outcomes
from qubes_ai.patterns import compute_pattern_features

REQUIRED_COLUMNS = ["ticker", "chart_start_date", "chart_end_date", "pattern_start_date", "pattern_type"]


def load_setups_csv(path: str) -> pd.DataFrame:
    rows = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"{path} is missing required column(s): {missing}")
    if "pattern_end_date" not in rows.columns:
        rows["pattern_end_date"] = ""
    return rows


def enrich_setup(row: pd.Series) -> dict | None:
    ticker = row["ticker"].strip()
    pattern_type = row["pattern_type"].strip()
    pattern_start_date = row["pattern_start_date"].strip()
    pattern_end_date = row["pattern_end_date"].strip() or None

    # extend the fetch window so there's enough forward data for the 13-week outcome
    # window even if chart_end_date was set tighter than that
    min_end = pd.Timestamp(pattern_start_date) + pd.Timedelta(weeks=14)
    chart_end = max(pd.Timestamp(row["chart_end_date"].strip()), min_end)

    df = fetch_ohlcv(ticker, row["chart_start_date"].strip(), chart_end.strftime("%Y-%m-%d"), "1d")
    if df.empty:
        print(f"warning: no data for {ticker}, skipping", file=sys.stderr)
        return None

    features = compute_pattern_features(df, pattern_type, pattern_start_date, pattern_end_date)
    outcomes = compute_outcomes(df, pattern_start_date, pattern_end_date)

    return {
        "ticker": ticker,
        "pattern_type": pattern_type,
        "chart_start_date": row["chart_start_date"].strip(),
        "chart_end_date": row["chart_end_date"].strip(),
        "pattern_start_date": pattern_start_date,
        "pattern_end_date": pattern_end_date,
        **features,
        **outcomes,
    }


def build_library(input_path: str, output_path: str) -> int:
    rows = load_setups_csv(input_path)
    enriched = []
    for _, row in rows.iterrows():
        if not row["ticker"].strip():
            continue
        result = enrich_setup(row)
        if result is not None:
            enriched.append(result)

    if not enriched:
        print("no setups enriched", file=sys.stderr)
        return 1

    result = pd.DataFrame(enriched)
    result.to_csv(output_path, index=False)
    print(f"wrote {len(result)} rows to {output_path}")
    return 0
