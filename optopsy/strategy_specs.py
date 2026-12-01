"""Strategy contracts shared by the simulator and presentation adapters.

Wrap a custom unsigned short single-leg strategy in StrategySpec with
``unsigned_short=True`` before passing it to simulate(). Built-in callables
continue to work directly. Signed multi-leg outputs need no conversion.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, Literal

import pandas as pd

from .trade_schema import TradeLayout


@dataclass(frozen=True)
class StrategySpec:
    name: str
    function: Callable[..., pd.DataFrame]
    description: str = ""
    is_calendar: bool = False
    option_type: Literal["call", "put"] | None = None
    minimum_strikes: int = 1
    unsigned_short: bool = False
    trade_layout: TradeLayout | None = None

    def __post_init__(self) -> None:
        if self.trade_layout is not None:
            object.__setattr__(self, "trade_layout", TradeLayout(self.trade_layout))
            if self.is_calendar and self.trade_layout != TradeLayout.CALENDAR:
                raise ValueError("Calendar strategies require a calendar trade layout")
            object.__setattr__(
                self, "is_calendar", self.trade_layout == TradeLayout.CALENDAR
            )
        if self.unsigned_short and self.trade_layout not in (None, TradeLayout.SINGLE):
            raise ValueError("unsigned_short requires a single-leg trade layout")

    def __call__(self, data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        return self.function(data, **kwargs)


@lru_cache(maxsize=1)
def get_strategy_specs() -> tuple[StrategySpec, ...]:
    """Return immutable built-in definitions without importing UI dependencies."""
    from . import strategies

    return (
        StrategySpec(
            "long_calls",
            strategies.long_calls,
            "Buy calls — bullish directional bet",
            False,
            "call",
            1,
            False,
            trade_layout=TradeLayout.SINGLE,
        ),
        StrategySpec(
            "long_puts",
            strategies.long_puts,
            "Buy puts — bearish directional bet",
            False,
            "put",
            1,
            False,
            trade_layout=TradeLayout.SINGLE,
        ),
        StrategySpec(
            "short_calls",
            strategies.short_calls,
            "Sell calls — bearish/neutral income",
            False,
            "call",
            1,
            True,
            trade_layout=TradeLayout.SINGLE,
        ),
        StrategySpec(
            "short_puts",
            strategies.short_puts,
            "Sell puts — bullish/neutral income",
            False,
            "put",
            1,
            True,
            trade_layout=TradeLayout.SINGLE,
        ),
        StrategySpec(
            "long_straddles",
            strategies.long_straddles,
            "Buy call + put at same strike — bet on large move in either direction",
            False,
            None,
            1,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "short_straddles",
            strategies.short_straddles,
            "Sell call + put at same strike — bet on low volatility",
            False,
            None,
            1,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "long_strangles",
            strategies.long_strangles,
            "Buy call + put at different strikes — cheaper volatility bet",
            False,
            None,
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "short_strangles",
            strategies.short_strangles,
            "Sell call + put at different strikes — wider neutral income",
            False,
            None,
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "long_call_spread",
            strategies.long_call_spread,
            "Bull call spread — capped-risk bullish trade",
            False,
            "call",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "short_call_spread",
            strategies.short_call_spread,
            "Bear call spread — bearish credit spread",
            False,
            "call",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "long_put_spread",
            strategies.long_put_spread,
            "Bear put spread — capped-risk bearish trade",
            False,
            "put",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "short_put_spread",
            strategies.short_put_spread,
            "Bull put spread — bullish credit spread",
            False,
            "put",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "long_call_butterfly",
            strategies.long_call_butterfly,
            "Long call butterfly — neutral, profits near middle strike",
            False,
            "call",
            3,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "short_call_butterfly",
            strategies.short_call_butterfly,
            "Short call butterfly — profits from large move",
            False,
            "call",
            3,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "long_put_butterfly",
            strategies.long_put_butterfly,
            "Long put butterfly — neutral, profits near middle strike",
            False,
            "put",
            3,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "short_put_butterfly",
            strategies.short_put_butterfly,
            "Short put butterfly — profits from large move",
            False,
            "put",
            3,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "iron_condor",
            strategies.iron_condor,
            "Iron condor — neutral income, profits when underlying stays in range",
            False,
            None,
            4,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "reverse_iron_condor",
            strategies.reverse_iron_condor,
            "Reverse iron condor — profits from large move in either direction",
            False,
            None,
            4,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "iron_butterfly",
            strategies.iron_butterfly,
            "Iron butterfly — neutral income, narrower range than iron condor",
            False,
            None,
            3,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "reverse_iron_butterfly",
            strategies.reverse_iron_butterfly,
            "Reverse iron butterfly — profits from large move",
            False,
            None,
            3,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "covered_call",
            strategies.covered_call,
            "Covered call — long stock + short call for income",
            False,
            "call",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "protective_put",
            strategies.protective_put,
            "Protective put — long stock + long put for downside protection",
            False,
            None,
            1,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "collar",
            strategies.collar,
            "Collar — long stock + short OTM call + long OTM put for hedged income",
            False,
            None,
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "cash_secured_put",
            strategies.cash_secured_put,
            "Cash-secured put — sell put with cash reserve, bullish/neutral income",
            False,
            "put",
            1,
            True,
            trade_layout=TradeLayout.SINGLE,
        ),
        StrategySpec(
            "call_back_spread",
            strategies.call_back_spread,
            "Call back spread — short 1 ITM call + long 2 OTM calls, bullish ratio",
            False,
            "call",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "put_back_spread",
            strategies.put_back_spread,
            "Put back spread — short 1 ITM put + long 2 OTM puts, bearish ratio",
            False,
            "put",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "call_front_spread",
            strategies.call_front_spread,
            "Call front spread — long 1 ITM call + short 2 OTM calls, neutral ratio",
            False,
            "call",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "put_front_spread",
            strategies.put_front_spread,
            "Put front spread — long 1 ITM put + short 2 OTM puts, neutral ratio",
            False,
            "put",
            2,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "long_call_condor",
            strategies.long_call_condor,
            "Long call condor — buy wings, sell body with all calls, neutral",
            False,
            "call",
            4,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "short_call_condor",
            strategies.short_call_condor,
            "Short call condor — sell wings, buy body with all calls, volatile",
            False,
            "call",
            4,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "long_put_condor",
            strategies.long_put_condor,
            "Long put condor — buy wings, sell body with all puts, neutral",
            False,
            "put",
            4,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "short_put_condor",
            strategies.short_put_condor,
            "Short put condor — sell wings, buy body with all puts, volatile",
            False,
            "put",
            4,
            False,
            trade_layout=TradeLayout.MULTI,
        ),
        StrategySpec(
            "long_call_calendar",
            strategies.long_call_calendar,
            "Long call calendar — short front-month, long back-month call at same strike",
            True,
            "call",
            1,
            False,
            trade_layout=TradeLayout.CALENDAR,
        ),
        StrategySpec(
            "short_call_calendar",
            strategies.short_call_calendar,
            "Short call calendar — long front-month, short back-month call at same strike",
            True,
            "call",
            1,
            False,
            trade_layout=TradeLayout.CALENDAR,
        ),
        StrategySpec(
            "long_put_calendar",
            strategies.long_put_calendar,
            "Long put calendar — short front-month, long back-month put at same strike",
            True,
            "put",
            1,
            False,
            trade_layout=TradeLayout.CALENDAR,
        ),
        StrategySpec(
            "short_put_calendar",
            strategies.short_put_calendar,
            "Short put calendar — long front-month, short back-month put at same strike",
            True,
            "put",
            1,
            False,
            trade_layout=TradeLayout.CALENDAR,
        ),
        StrategySpec(
            "long_call_diagonal",
            strategies.long_call_diagonal,
            "Long call diagonal — short front-month, long back-month call at different strikes",
            True,
            "call",
            2,
            False,
            trade_layout=TradeLayout.CALENDAR,
        ),
        StrategySpec(
            "short_call_diagonal",
            strategies.short_call_diagonal,
            "Short call diagonal — long front-month, short back-month call at different strikes",
            True,
            "call",
            2,
            False,
            trade_layout=TradeLayout.CALENDAR,
        ),
        StrategySpec(
            "long_put_diagonal",
            strategies.long_put_diagonal,
            "Long put diagonal — short front-month, long back-month put at different strikes",
            True,
            "put",
            2,
            False,
            trade_layout=TradeLayout.CALENDAR,
        ),
        StrategySpec(
            "short_put_diagonal",
            strategies.short_put_diagonal,
            "Short put diagonal — long front-month, short back-month put at different strikes",
            True,
            "put",
            2,
            False,
            trade_layout=TradeLayout.CALENDAR,
        ),
    )


def resolve_strategy_spec(strategy: Callable[..., Any]) -> StrategySpec | None:
    """Resolve by callable identity, preserving explicit specs through partials."""
    while isinstance(strategy, partial):
        strategy = strategy.func
    if isinstance(strategy, StrategySpec):
        return strategy
    return next(
        (spec for spec in get_strategy_specs() if spec.function is strategy), None
    )
