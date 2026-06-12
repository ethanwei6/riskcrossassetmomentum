"""Data loading, validation, and deterministic demo-data generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from risk_momentum.config import DEFAULT_TICKERS


def ensure_datetime_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted by a timezone-naive DatetimeIndex."""

    out = frame.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def load_price_csv(path: str | Path) -> pd.DataFrame:
    """Load prices from either a wide CSV or a long date/ticker/value CSV."""

    raw = pd.read_csv(path)
    lower_columns = {column.lower(): column for column in raw.columns}

    if {"date", "ticker"}.issubset(lower_columns):
        value_column = None
        for candidate in ("adjusted_close", "adj_close", "close", "price"):
            if candidate in lower_columns:
                value_column = lower_columns[candidate]
                break
        if value_column is None:
            raise ValueError(
                "Long price CSV must include adjusted_close, adj_close, close, or price."
            )
        prices = raw.pivot(
            index=lower_columns["date"],
            columns=lower_columns["ticker"],
            values=value_column,
        )
    else:
        date_column = lower_columns.get("date", raw.columns[0])
        prices = raw.set_index(date_column)

    prices = prices.apply(pd.to_numeric, errors="coerce")
    return ensure_datetime_index(prices)


def save_price_csv(prices: pd.DataFrame, path: str | Path) -> None:
    """Save a wide adjusted-close price matrix."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_datetime_index(prices).to_csv(output_path, index_label="date")


def download_yfinance_prices(
    tickers: tuple[str, ...] | list[str] = DEFAULT_TICKERS,
    start: str = "2006-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices from yfinance.

    yfinance is intentionally imported inside the function so tests and offline
    demos do not require network/data-source dependencies.
    """

    try:
        import yfinance as yf
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "yfinance is required for download_yfinance_prices. "
            "Install the project with `pip install -e .` before using download-data."
        ) from exc

    downloaded = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    if downloaded.empty:
        raise ValueError("No price data returned by yfinance.")

    if isinstance(downloaded.columns, pd.MultiIndex):
        if "Close" not in downloaded.columns.get_level_values(0):
            raise ValueError("Downloaded data does not contain Close prices.")
        prices = downloaded["Close"]
    elif "Close" in downloaded.columns:
        prices = downloaded[["Close"]]
        prices.columns = list(tickers)[:1]
    else:
        prices = downloaded

    return ensure_datetime_index(prices.dropna(how="all"))


def validate_prices(prices: pd.DataFrame) -> dict[str, object]:
    """Return lightweight data-quality diagnostics for a price matrix."""

    clean = ensure_datetime_index(prices)
    numeric = clean.apply(pd.to_numeric, errors="coerce")
    returns = compute_simple_returns(numeric)
    missing_by_ticker = numeric.isna().mean().sort_values(ascending=False)
    first_valid = numeric.apply(lambda column: column.first_valid_index())
    non_positive = (numeric <= 0).sum()
    extreme_returns = (returns.abs() > 0.25).sum()

    return {
        "start": str(numeric.index.min().date()) if len(numeric.index) else None,
        "end": str(numeric.index.max().date()) if len(numeric.index) else None,
        "rows": int(len(numeric)),
        "columns": list(numeric.columns),
        "missing_fraction_by_ticker": missing_by_ticker.to_dict(),
        "first_valid_date_by_ticker": {
            ticker: str(value.date()) if pd.notna(value) else None
            for ticker, value in first_valid.items()
        },
        "non_positive_prices_by_ticker": non_positive.astype(int).to_dict(),
        "extreme_daily_returns_by_ticker": extreme_returns.astype(int).to_dict(),
    }


def compute_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily simple returns from adjusted prices."""

    clean = ensure_datetime_index(prices)
    returns = clean.pct_change(fill_method=None)
    return returns.replace([np.inf, -np.inf], np.nan)


def make_demo_prices(
    start: str = "2006-01-03",
    end: str = "2025-12-31",
    tickers: tuple[str, ...] = DEFAULT_TICKERS,
    seed: int = 7,
) -> pd.DataFrame:
    """Create deterministic synthetic regime data for tests and offline demos.

    This data is intentionally not a substitute for real market data. It exists
    to make CI, examples, and smoke tests reproducible without network access.
    """

    dates = pd.bdate_range(start=start, end=end)
    rng = np.random.default_rng(seed)
    n_dates = len(dates)

    regimes = pd.DataFrame(
        {
            "risk_drift": 0.00020,
            "risk_vol": 0.0080,
            "rates_drift": 0.00003,
            "rates_vol": 0.0040,
            "inflation_drift": 0.00002,
            "inflation_vol": 0.0050,
            "dollar_drift": 0.00000,
            "dollar_vol": 0.0035,
        },
        index=dates,
    )

    crisis_mask = (dates >= "2007-10-01") & (dates <= "2009-03-31")
    covid_mask = (dates >= "2020-02-01") & (dates <= "2020-04-30")
    inflation_mask = (dates >= "2022-01-01") & (dates <= "2022-12-31")

    regimes.loc[crisis_mask, ["risk_drift", "risk_vol", "rates_drift", "rates_vol"]] = (
        -0.00065,
        0.0230,
        0.00032,
        0.0090,
    )
    regimes.loc[covid_mask, ["risk_drift", "risk_vol", "rates_drift", "rates_vol"]] = (
        -0.00095,
        0.0320,
        0.00018,
        0.0110,
    )
    regimes.loc[inflation_mask, ["risk_drift", "risk_vol", "rates_drift", "rates_vol"]] = (
        -0.00025,
        0.0150,
        -0.00042,
        0.0120,
    )
    regimes.loc[inflation_mask, ["inflation_drift", "inflation_vol", "dollar_drift"]] = (
        0.00032,
        0.0140,
        0.00020,
    )

    factors = pd.DataFrame(index=dates)
    for factor in ("risk", "rates", "inflation", "dollar"):
        drift = regimes[f"{factor}_drift"].to_numpy()
        vol = regimes[f"{factor}_vol"].to_numpy()
        factors[factor] = drift + vol * rng.standard_normal(n_dates)

    exposures = {
        "SPY": (1.00, -0.20, 0.05, -0.10, 0.006),
        "QQQ": (1.20, -0.25, 0.02, -0.12, 0.008),
        "IWM": (1.25, -0.15, 0.08, -0.08, 0.010),
        "EFA": (0.90, -0.10, 0.08, -0.25, 0.008),
        "EEM": (1.10, -0.05, 0.15, -0.35, 0.012),
        "TLT": (-0.35, 1.45, -0.25, 0.05, 0.008),
        "IEF": (-0.15, 0.75, -0.12, 0.02, 0.004),
        "SHY": (-0.03, 0.20, -0.04, 0.01, 0.0015),
        "GLD": (0.05, 0.15, 0.85, -0.20, 0.009),
        "SLV": (0.25, 0.05, 1.15, -0.25, 0.014),
        "DBC": (0.35, -0.10, 1.05, -0.15, 0.010),
        "UUP": (-0.20, 0.05, -0.25, 1.00, 0.004),
        "VNQ": (0.95, -0.45, 0.10, -0.06, 0.011),
        "HYG": (0.65, -0.15, 0.04, -0.05, 0.006),
        "LQD": (0.25, 0.45, -0.05, 0.02, 0.004),
    }

    returns = pd.DataFrame(index=dates)
    for ticker in tickers:
        risk_beta, rates_beta, inflation_beta, dollar_beta, idio_vol = exposures.get(
            ticker,
            (0.6, 0.0, 0.0, 0.0, 0.008),
        )
        asset_returns = (
            risk_beta * factors["risk"].to_numpy()
            + rates_beta * factors["rates"].to_numpy()
            + inflation_beta * factors["inflation"].to_numpy()
            + dollar_beta * factors["dollar"].to_numpy()
            + idio_vol * rng.standard_normal(n_dates)
        )
        returns[ticker] = np.clip(asset_returns, -0.35, 0.35)

    prices = 100.0 * (1.0 + returns).cumprod()
    return ensure_datetime_index(prices)
