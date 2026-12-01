"""Explicit built-in tool composition; importing handlers has no registry effects."""


def build_builtin_handlers() -> dict:
    from . import (
        _charts,
        _data_inspector,
        _quality_checks,
        _results_manager,
        _signals_builder,
        _simulators,
        _strategy_runners,
    )

    return {
        "create_chart": _charts._handle_create_chart,
        "plot_vol_surface": _charts._handle_plot_vol_surface,
        "iv_term_structure": _charts._handle_iv_term_structure,
        "load_csv_data": _data_inspector._handle_load_csv_data,
        "preview_data": _data_inspector._handle_preview_data,
        "describe_data": _data_inspector._handle_describe_data,
        "suggest_strategy_params": _data_inspector._handle_suggest_strategy_params,
        "check_data_quality": _quality_checks._handle_check_data_quality,
        "inspect_cache": _results_manager._handle_inspect_cache,
        "clear_cache": _results_manager._handle_clear_cache,
        "compare_results": _results_manager._handle_compare_results,
        "list_results": _results_manager._handle_list_results,
        "query_results": _results_manager._handle_query_results,
        "summarize_session": _results_manager._handle_summarize_session,
        "build_signal": _signals_builder._handle_build_signal,
        "build_custom_signal": _signals_builder._handle_build_custom_signal,
        "preview_signal": _signals_builder._handle_preview_signal,
        "list_signals": _signals_builder._handle_list_signals,
        "fetch_stock_data": _signals_builder._handle_fetch_stock_data,
        "simulate": _simulators._handle_simulate,
        "get_simulation_trades": _simulators._handle_get_simulation_trades,
        "run_strategy": _strategy_runners._handle_run_strategy,
        "scan_strategies": _strategy_runners._handle_scan_strategies,
    }
