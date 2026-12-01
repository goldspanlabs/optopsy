"""Typed execution context and shared dispatch utilities.

Handlers depend on this module rather than importing their own dispatcher.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from optopsy.strategy_specs import get_strategy_specs

from ._helpers import ToolResult


@dataclass(frozen=True)
class ToolContext:
    dataset: pd.DataFrame | None
    signals: dict[str, pd.DataFrame]
    datasets: dict[str, pd.DataFrame]
    results: dict[str, dict]
    result: Callable[..., ToolResult]


def _fmt_pf(value: float) -> str:
    """Format profit_factor for display, handling infinity and NaN."""
    if value != value:  # NaN check
        return "N/A"
    if value == float("inf"):
        return "\u221e (no losses)"
    return f"{value:.2f}"


# Minimum distinct strikes per quote_date needed for multi-leg strategies.
_STRIKE_THRESHOLDS = {
    spec.name: spec.minimum_strikes
    for spec in get_strategy_specs()
    if spec.minimum_strikes > 1
}


def _check_per_date_uniqueness(
    df: pd.DataFrame,
    column: str,
    threshold: int,
    section_title: str,
    unit_label: str,
    strategy_name: str,
    findings: list[str],
    display_parts: list[str],
) -> None:
    """Check that each quote_date has at least *threshold* unique values in *column*."""
    per_date = df.groupby("quote_date")[column].nunique()
    below = per_date[per_date < threshold]
    if not below.empty:
        n_below = len(below)
        total = len(per_date)
        sample = [
            str(d.date()) if hasattr(d, "date") else str(d) for d in below.index[:5]
        ]
        findings.append(
            f"WARN: {n_below}/{total} dates have < {threshold} "
            f"{unit_label} (needed for {strategy_name})"
        )
        display_parts.append(
            f"**{section_title}** — {n_below}/{total} dates "
            f"have fewer than {threshold} {unit_label}\n"
            f"Sample dates: {', '.join(sample)}\n"
        )
    else:
        findings.append(
            f"PASS: all dates have \u2265 {threshold} {unit_label} for {strategy_name}"
        )
        display_parts.append(
            f"**{section_title}** — all dates have \u2265 {threshold} {unit_label}\n"
        )


def _resolve_dataset(
    name: str | None,
    active: pd.DataFrame | None,
    dss: dict[str, pd.DataFrame],
) -> pd.DataFrame | None:
    """Return the dataset for *name*, falling back to *active*."""
    if name:
        return dss.get(name)
    return active


def _require_dataset(
    arguments: dict[str, Any],
    dataset: pd.DataFrame | None,
    datasets: dict[str, pd.DataFrame],
    _result: Callable[..., ToolResult],
) -> tuple[pd.DataFrame | None, str, ToolResult | None]:
    """Resolve a dataset or return an error ToolResult.

    Returns ``(active_ds, label, error_result)``.  ``label`` is the
    human-readable dataset name (explicit name, last-loaded key, or
    ``"Dataset"``).  When ``error_result`` is not None the caller should
    return it immediately.
    """
    ds_name = arguments.get("dataset_name")
    active_ds = _resolve_dataset(ds_name, dataset, datasets)
    label = ds_name or (list(datasets.keys())[-1] if datasets else "Dataset")
    if active_ds is not None:
        return active_ds, label, None
    if datasets:
        return (
            None,
            label,
            _result(
                f"Dataset '{ds_name}' not found. Available: {list(datasets.keys())}"
            ),
        )
    return None, label, _result("No dataset loaded. Load data first.")
