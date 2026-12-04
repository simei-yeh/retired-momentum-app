import argparse
import sys

import pandas as pd

from qubes_ai.data import fetch_ohlcv
from qubes_ai.indicators import add_indicators
from qubes_ai.setups import build_library

COLUMNS = [
    "ticker",
    "interval",
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "ema_10",
    "ema_20",
    "sma_50",
    "sma_100",
    "ema_10_x_multiplier",
    "atr_14",
    "adr_14",
    "adr_14_pct",
]


def load_jobs_from_csv(
    path: str, default_start: str | None, default_end: str | None, default_interval: str
) -> list[tuple[str, str, str, str]]:
    """Read a CSV with a required 'ticker' column and optional per-row 'interval'/'start'/'end'
    overrides. Rows missing a value fall back to the CLI-level defaults."""
    rows = pd.read_csv(path, dtype=str).fillna("")
    if "ticker" not in rows.columns:
        raise ValueError(f"{path} must have a 'ticker' column")

    jobs = []
    for _, row in rows.iterrows():
        ticker = row["ticker"].strip()
        if not ticker:
            continue
        interval = row.get("interval", "").strip() or default_interval
        start = row.get("start", "").strip() or default_start
        end = row.get("end", "").strip() or default_end
        if not start or not end:
            print(
                f"warning: skipping {ticker} ({interval}) - no start/end (set --start/--end "
                "or add start/end columns to the CSV)",
                file=sys.stderr,
            )
            continue
        jobs.append((ticker, interval, start, end))
    return jobs


def run(jobs: list[tuple[str, str, str, str]], multiplier: float, output: str) -> int:
    frames = []
    for ticker, interval, start, end in jobs:
        df = fetch_ohlcv(ticker, start, end, interval)
        if df.empty:
            print(f"warning: no data for {ticker} ({interval}, {start} to {end})", file=sys.stderr)
            continue
        df = add_indicators(df, ema_multiplier=multiplier)
        df.insert(0, "interval", interval)
        df.insert(0, "ticker", ticker)
        frames.append(df[COLUMNS])

    if not frames:
        print("no data fetched for any ticker", file=sys.stderr)
        return 1

    result = pd.concat(frames, ignore_index=True)
    result.to_csv(output, index=False)
    print(f"wrote {len(result)} rows to {output}")
    return 0


def _run_screen(args: argparse.Namespace) -> int:
    if not args.tickers and not args.tickers_file:
        raise SystemExit("provide tickers as arguments or via --tickers-file")

    jobs: list[tuple[str, str, str, str]] = []
    if args.tickers_file:
        jobs.extend(load_jobs_from_csv(args.tickers_file, args.start, args.end, args.interval))
    for ticker in args.tickers:
        if not args.start or not args.end:
            raise SystemExit("--start and --end are required when passing tickers directly")
        jobs.append((ticker, args.interval, args.start, args.end))

    return run(jobs, args.multiplier, args.output)


def _run_setups(args: argparse.Namespace) -> int:
    return build_library(args.input, args.output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Momentum screener and setup-library tools for qubes-ai"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    screen = subparsers.add_parser(
        "screen", help="fetch OHLCV and momentum indicators for a list of tickers"
    )
    screen.add_argument(
        "tickers", nargs="*", help="ticker symbols, e.g. AAPL MSFT NVDA (alternative to --tickers-file)"
    )
    screen.add_argument(
        "--tickers-file",
        help="CSV with a 'ticker' column, and optional 'interval'/'start'/'end' columns for "
        "per-row overrides of the defaults below",
    )
    screen.add_argument("--start", help="default start date, e.g. 2025-01-01")
    screen.add_argument("--end", help="default end date, e.g. 2025-08-01")
    screen.add_argument(
        "--interval",
        default="1d",
        help="default bar interval, e.g. 1d, 1wk, 1h (intraday history is limited by yfinance)",
    )
    screen.add_argument(
        "--multiplier", type=float, default=1.25, help="EMA10 multiplier (default 1.25)"
    )
    screen.add_argument("--output", default="output.csv", help="output CSV path")
    screen.set_defaults(func=_run_screen)

    setups = subparsers.add_parser(
        "setups", help="enrich a labeled setup library with pattern features and outcomes"
    )
    setups.add_argument(
        "--input",
        required=True,
        help="CSV with columns: ticker, chart_start_date, chart_end_date, pattern_start_date, "
        "pattern_type, and optional pattern_end_date",
    )
    setups.add_argument("--output", default="setups_enriched.csv", help="output CSV path")
    setups.set_defaults(func=_run_setups)

    args = parser.parse_args()
    sys.exit(args.func(args))
