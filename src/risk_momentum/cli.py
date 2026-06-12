"""Command-line interface for the risk-managed momentum project."""

from __future__ import annotations

import argparse
from pathlib import Path

from risk_momentum.config import DEFAULT_TICKERS
from risk_momentum.data import (
    download_yfinance_prices,
    load_price_csv,
    make_demo_prices,
    save_price_csv,
)
from risk_momentum.report import run_research_pipeline


def _parse_tickers(value: str | None) -> tuple[str, ...]:
    if not value:
        return DEFAULT_TICKERS
    return tuple(ticker.strip().upper() for ticker in value.split(",") if ticker.strip())


def run_demo(args: argparse.Namespace) -> None:
    prices = make_demo_prices(start=args.start, end=args.end, tickers=_parse_tickers(args.tickers))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_price_csv(prices, output_dir / "synthetic_demo_prices.csv")
    paths = run_research_pipeline(
        prices=prices,
        output_dir=output_dir,
        data_label="synthetic_demo_data",
        synthetic=True,
        include_robustness=not args.skip_robustness,
    )
    print(f"Wrote demo report to {paths['report']}")


def download_data(args: argparse.Namespace) -> None:
    prices = download_yfinance_prices(
        tickers=_parse_tickers(args.tickers),
        start=args.start,
        end=args.end,
    )
    save_price_csv(prices, args.output)
    print(f"Wrote prices to {args.output}")


def run_backtest(args: argparse.Namespace) -> None:
    prices = load_price_csv(args.prices)
    paths = run_research_pipeline(
        prices=prices,
        output_dir=args.output_dir,
        data_label=str(args.prices),
        synthetic=False,
        include_robustness=not args.skip_robustness,
    )
    print(f"Wrote research report to {paths['report']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="risk-momentum",
        description="Risk-managed cross-asset momentum research pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("run-demo", help="Run the full pipeline on synthetic demo data.")
    demo.add_argument("--start", default="2006-01-03")
    demo.add_argument("--end", default="2025-12-31")
    demo.add_argument("--tickers", default=None, help="Comma-separated ticker override.")
    demo.add_argument("--output-dir", default="reports/generated/demo")
    demo.add_argument("--skip-robustness", action="store_true")
    demo.set_defaults(func=run_demo)

    download = subparsers.add_parser(
        "download-data",
        help="Download public ETF data with yfinance.",
    )
    download.add_argument("--start", default="2006-01-01")
    download.add_argument("--end", default=None)
    download.add_argument("--tickers", default=None, help="Comma-separated ticker override.")
    download.add_argument("--output", default="data/raw/yfinance_prices.csv")
    download.set_defaults(func=download_data)

    backtest = subparsers.add_parser("run-backtest", help="Run the pipeline on a saved price CSV.")
    backtest.add_argument("--prices", required=True)
    backtest.add_argument("--output-dir", default="reports/generated/live")
    backtest.add_argument("--skip-robustness", action="store_true")
    backtest.set_defaults(func=run_backtest)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
