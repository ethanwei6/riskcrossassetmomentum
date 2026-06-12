"""Optional matplotlib chart helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _load_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for plotting. Install the package with the viz extra."
        ) from exc
    return plt


def save_equity_curve_plot(equity_curves: pd.DataFrame, output_path: str | Path) -> None:
    """Save a simple equity-curve chart."""

    plt = _load_pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6))
    equity_curves.plot(ax=ax)
    ax.set_title("Strategy Equity Curves")
    ax.set_ylabel("Growth of $1")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def save_drawdown_plot(drawdowns: pd.DataFrame, output_path: str | Path) -> None:
    """Save a drawdown chart."""

    plt = _load_pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    drawdowns.plot(ax=ax)
    ax.set_title("Strategy Drawdowns")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
