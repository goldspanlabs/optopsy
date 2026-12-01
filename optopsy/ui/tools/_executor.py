"""Tool handler registry, shared utilities, and main dispatcher.

Built-in handlers are assembled explicitly by ``build_builtin_handlers()``
and invoked by ``execute_tool()`` with a typed ``ToolContext``.  Handlers receive the current session state (active
dataset, named datasets, signals, results) and return a ``ToolResult`` that
carries updated state back to the agent loop.

Handler implementations live in focused submodules:

- ``_data_inspector`` — preview_data, describe_data, suggest_strategy_params
- ``_quality_checks`` — check_data_quality + per-date uniqueness helpers
- ``_signals_builder`` — build_signal, preview_signal, list_signals, fetch_stock_data
- ``_strategy_runners`` — run_strategy, scan_strategies
- ``_simulators`` — simulate, get_simulation_trades
- ``_results_manager`` — compare_results, list_results, inspect_cache, clear_cache
- ``_charts`` — create_chart, plot_vol_surface, iv_term_structure
"""

import logging
from collections.abc import Callable
from typing import Any

import pandas as pd

from ..providers import get_provider_for_tool
from ._builtins import build_builtin_handlers
from ._dispatch import (
    ToolContext,
)
from ._helpers import (
    ToolResult,
    _df_to_markdown,
)

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool handler registry
# ---------------------------------------------------------------------------

_TOOL_HANDLERS: dict[str, Callable[..., ToolResult]] = build_builtin_handlers()

_PLUGINS_LOADED = False


def _ensure_plugins_loaded() -> None:
    """Load plugin tool handlers and arg models (runs once)."""
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return

    try:
        from ._models import TOOL_ARG_MODELS
        from ._schemas import get_plugin_tool_contracts

        for name, contract in get_plugin_tool_contracts().items():
            if contract.handler is None:
                continue

            def adapted(arguments, context, _handler=contract.handler):
                return _handler(
                    arguments,
                    context.dataset,
                    context.signals,
                    context.datasets,
                    context.results,
                    context.result,
                )

            _TOOL_HANDLERS[name] = adapted
            if contract.model is not None:
                TOOL_ARG_MODELS[name] = contract.model
    except Exception:
        _log.warning("Plugin tool initialization failed", exc_info=True)

    _PLUGINS_LOADED = True


_CACHEABLE_TOOLS = ("run_strategy", "scan_strategies", "simulate")


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    dataset: pd.DataFrame | None,
    signals: dict[str, pd.DataFrame] | None = None,
    datasets: dict[str, pd.DataFrame] | None = None,
    results: dict[str, dict] | None = None,
    dataset_fingerprint: str | None = None,
    uploaded_files: dict[str, str] | None = None,
) -> ToolResult:
    """
    Execute a tool call and return a ToolResult.

    The ToolResult contains a concise ``llm_summary`` (sent to the LLM) and a
    richer ``user_display`` (shown in the chat UI).  The ``dataset`` field
    carries the currently-active DataFrame forward.  The ``signals`` dict
    carries named signal date DataFrames across tool calls.  The ``datasets``
    dict is the named-dataset registry (ticker/filename -> DataFrame) that
    allows multiple datasets to be active simultaneously.  The ``results`` dict
    is the session-scoped strategy run registry.
    """
    _ensure_plugins_loaded()

    if signals is None:
        signals = {}
    if datasets is None:
        datasets = {}
    if results is None:
        results = {}

    # --- Pydantic validation gate ---
    # Lazy import: _models pulls in pydantic which is an optional UI dep.
    from ._models import TOOL_ARG_MODELS

    model_cls = TOOL_ARG_MODELS.get(tool_name)
    provider = get_provider_for_tool(tool_name)
    if model_cls is None and provider is not None:
        model_cls = provider.get_arg_model(tool_name)
    if model_cls is not None:
        from pydantic import ValidationError

        try:
            validated = model_cls.model_validate(arguments)
            arguments = validated.model_dump(mode="json", exclude_none=True)
        except ValidationError as e:
            items = []
            for err in e.errors():
                loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
                items.append(f"{loc}: {err.get('msg', 'invalid value')}")
            error_text = "; ".join(items)
            if len(error_text) > 500:
                error_text = f"{error_text[:497]}..."
            return ToolResult(
                f"Invalid arguments for {tool_name}: {error_text}",
                dataset,
                signals=signals,
                datasets=datasets,
                results=results,
            )

    # Inject internal metadata AFTER validation so Pydantic doesn't strip it.
    if dataset_fingerprint and tool_name in _CACHEABLE_TOOLS:
        arguments = {**arguments, "_dataset_fingerprint": dataset_fingerprint}
    if uploaded_files is not None and tool_name == "load_csv_data":
        arguments = {**arguments, "_uploaded_file_paths": uploaded_files}

    # Helper to build a ToolResult that always carries state forward.
    def _result(
        llm_summary: str,
        ds: pd.DataFrame | None = dataset,
        user_display: str | None = None,
        sigs: dict[str, pd.DataFrame] | None = None,
        dss: dict[str, pd.DataFrame] | None = None,
        active_name: str | None = None,
        res: dict[str, dict] | None = None,
        chart_figure: Any = None,
        result_df: pd.DataFrame | None = None,
    ) -> ToolResult:
        return ToolResult(
            llm_summary,
            ds,
            user_display,
            sigs if sigs is not None else signals,
            dss if dss is not None else datasets,
            active_name,
            res if res is not None else results,
            chart_figure=chart_figure,
            result_df=result_df,
        )

    # Check the handler registry first
    handler = _TOOL_HANDLERS.get(tool_name)
    if handler is not None:
        return handler(
            arguments, ToolContext(dataset, signals, datasets, results, _result)
        )

    # Generic data-provider dispatch (external providers like EODHD)
    if provider is not None:
        try:
            summary, df = provider.execute(tool_name, arguments)
            if df is not None:
                if not provider.replaces_dataset(tool_name):
                    # Display-only tool (e.g. stock prices) — show but keep
                    # the current active dataset unchanged.
                    display = f"{summary}\n\n{_df_to_markdown(df)}"
                    return _result(summary, user_display=display)
                # Derive a label from the ticker symbol in the data if possible.
                label: str
                if "underlying_symbol" in df.columns:
                    syms = df["underlying_symbol"].unique()
                    label = syms[0] if len(syms) == 1 else str(list(syms))
                else:
                    label = tool_name
                updated_datasets = {**datasets, label: df}
                display = f"{summary}\n\nFirst 5 rows:\n{_df_to_markdown(df.head())}"
                if len(updated_datasets) > 1:
                    summary += f"\nActive datasets: {list(updated_datasets.keys())}"
                return _result(
                    summary, df, display, dss=updated_datasets, active_name=label
                )
            return _result(summary)
        except Exception as e:
            return _result(f"Error running {tool_name}: {e}")

    available = list(_TOOL_HANDLERS.keys())
    return _result(f"Unknown tool: {tool_name}. Available: {', '.join(available)}")
