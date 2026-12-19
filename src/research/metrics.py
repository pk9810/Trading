"""Deterministic performance statistics and offline benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from statistics import mean, stdev

from .models import ClosedTrade, DailyEquity, Fill, ReplayConfig


@dataclass(frozen=True, slots=True)
class Summary:
    status: str
    initial_cash: Decimal
    final_equity: Decimal | None
    total_return: float | None
    cagr: float | None
    sharpe: float | None
    sortino: float | None
    profit_factor: float | None
    max_drawdown: float | None
    trade_count: int
    net_expectancy: Decimal | None
    win_rate: float | None
    average_win: Decimal | None
    average_loss: Decimal | None
    payoff_ratio: float | None
    gross_pnl: Decimal
    net_pnl: Decimal
    total_fees: Decimal
    fees_to_gross_profit: float | None
    observed_days: int
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    name: str
    daily: tuple[DailyEquity, ...]
    total_return: float | None
    cagr: float | None
    sharpe: float | None
    max_drawdown: float | None
    status: str


def _returns(daily: tuple[DailyEquity, ...]) -> list[float]:
    values: list[float] = []
    previous: Decimal | None = None
    for point in daily:
        if point.equity is None or point.equity <= 0:
            previous = None
            continue
        if previous is not None:
            values.append(float((point.equity - previous) / previous))
        previous = point.equity
    return values


def _sharpe(daily: tuple[DailyEquity, ...]) -> float | None:
    returns = _returns(daily)
    if len(returns) < 2:
        return None
    deviation = stdev(returns)
    if deviation == 0:
        return None
    return mean(returns) / deviation * math.sqrt(252)


def _sortino(daily: tuple[DailyEquity, ...]) -> float | None:
    returns = _returns(daily)
    if len(returns) < 2:
        return None
    downside_deviation = math.sqrt(mean(min(value, 0.0) ** 2 for value in returns))
    if downside_deviation == 0:
        return None
    return mean(returns) / downside_deviation * math.sqrt(252)


def _cagr(daily: tuple[DailyEquity, ...], initial_cash: Decimal) -> float | None:
    complete = [point for point in daily if point.equity is not None]
    if len(complete) < 2 or initial_cash <= 0 or complete[-1].equity <= 0:
        return None
    elapsed_days = (complete[-1].session_date - complete[0].session_date).days
    if elapsed_days < 365:
        return None
    ending = complete[-1].equity
    assert ending is not None
    years = elapsed_days / 365.2425
    return float((ending / initial_cash) ** (Decimal(1) / Decimal(str(years))) - 1)


def _max_drawdown(daily: tuple[DailyEquity, ...], initial_cash: Decimal) -> float | None:
    complete = [point.equity for point in daily if point.equity is not None]
    if not complete:
        return None
    peak = initial_cash
    maximum = Decimal(0)
    for equity in complete:
        assert equity is not None
        peak = max(peak, equity)
        if peak > 0:
            maximum = max(maximum, (peak - equity) / peak)
    return float(maximum)


def summarize(
    config: ReplayConfig,
    daily: tuple[DailyEquity, ...],
    trades: tuple[ClosedTrade, ...],
    data_errors: tuple[str, ...] = (),
    fills: tuple[Fill, ...] | None = None,
    terminal_cash: Decimal | None = None,
    terminal_open_positions: bool | None = None,
) -> Summary:
    complete = [point for point in daily if point.equity is not None]
    # The last observation, not the last historically complete observation, is
    # authoritative. A flat replay can always value terminal equity as actual cash.
    final_equity = daily[-1].equity if daily else None
    cutoff = min(config.end, config.as_of)
    terminal_mark_stale = bool(
        terminal_open_positions
        and (not daily or cutoff > daily[-1].timestamp)
    )
    if terminal_open_positions is False and terminal_cash is not None:
        final_equity = terminal_cash
    elif terminal_mark_stale or (
        fills and daily and max(fill.timestamp for fill in fills) > daily[-1].timestamp
    ):
        # Any later cutoff or fill invalidates an earlier close-only equity value.
        # Open positions require a fresh executable terminal mark, not stale equity.
        final_equity = None
    winning_trades = [trade for trade in trades if trade.net_pnl > 0]
    losing_trades = [trade for trade in trades if trade.net_pnl < 0]
    wins = sum((trade.net_pnl for trade in winning_trades), Decimal(0))
    losses = sum((-trade.net_pnl for trade in losing_trades), Decimal(0))
    profit_factor = float(wins / losses) if losses > 0 else None
    sharpe = _sharpe(daily)
    sortino = _sortino(daily)
    cagr = _cagr(daily, config.initial_cash)
    drawdown = _max_drawdown(daily, config.initial_cash)
    gross_pnl = sum((trade.gross_pnl for trade in trades), Decimal(0))
    net_pnl = sum((trade.net_pnl for trade in trades), Decimal(0))
    gross_profit = sum(
        (trade.gross_pnl for trade in trades if trade.gross_pnl > 0), Decimal(0)
    )
    closed_trade_fees = sum((trade.fees for trade in trades), Decimal(0))
    total_fees = (
        sum((fill.fee for fill in fills), Decimal(0))
        if fills is not None
        else closed_trade_fees
    )
    average_win = wins / len(winning_trades) if winning_trades else None
    average_loss = losses / len(losing_trades) if losing_trades else None

    reasons = list(data_errors)
    if terminal_mark_stale:
        reasons.append("terminal equity requires fresh marks for open positions")
    if len(trades) < config.minimum_trades:
        reasons.append(f"insufficient closed trades: {len(trades)} < {config.minimum_trades}")
    if len(complete) < config.minimum_days:
        reasons.append(f"insufficient daily observations: {len(complete)} < {config.minimum_days}")
    if sharpe is None:
        reasons.append("Sharpe is undefined for the available return sample")
    if cagr is None:
        reasons.append("CAGR requires at least 365 elapsed days and positive equity")
    if profit_factor is None:
        reasons.append("profit factor is undefined without at least one losing trade")
    if data_errors:
        status = "invalid_data"
    elif reasons:
        status = "insufficient_sample"
    else:
        status = "ok"
    return Summary(
        status=status,
        initial_cash=config.initial_cash,
        final_equity=final_equity,
        total_return=(
            float((final_equity - config.initial_cash) / config.initial_cash)
            if final_equity is not None
            else None
        ),
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        profit_factor=profit_factor,
        max_drawdown=drawdown,
        trade_count=len(trades),
        net_expectancy=net_pnl / len(trades) if trades else None,
        win_rate=len(winning_trades) / len(trades) if trades else None,
        average_win=average_win,
        average_loss=average_loss,
        payoff_ratio=(
            float(average_win / average_loss)
            if average_win is not None and average_loss is not None and average_loss > 0
            else None
        ),
        gross_pnl=gross_pnl,
        net_pnl=net_pnl,
        total_fees=total_fees,
        fees_to_gross_profit=(
            float(closed_trade_fees / gross_profit) if gross_profit > 0 else None
        ),
        observed_days=len(complete),
        reasons=tuple(reasons),
    )


def summarize_benchmark(
    name: str,
    daily: tuple[DailyEquity, ...],
    initial_cash: Decimal,
    *,
    terminal_mark: DailyEquity | None = None,
) -> BenchmarkResult:
    complete = [point for point in daily if point.equity is not None]
    # An intraday cutoff values total return without becoming a synthetic daily
    # observation in Sharpe, CAGR, drawdown, or the preserved daily point series.
    final_equity = (
        terminal_mark.equity
        if terminal_mark is not None
        else (daily[-1].equity if daily else None)
    )
    total_return = (
        float((final_equity - initial_cash) / initial_cash)
        if final_equity is not None and initial_cash > 0
        else None
    )
    if terminal_mark is not None and terminal_mark.equity is None:
        status = "unavailable"
    else:
        status = (
            "ok"
            if len(complete) >= 2 and len(complete) == len(daily)
            else "insufficient_sample"
        )
    return BenchmarkResult(
        name=name,
        daily=daily,
        total_return=total_return,
        cagr=_cagr(daily, initial_cash),
        sharpe=_sharpe(daily),
        max_drawdown=_max_drawdown(daily, initial_cash),
        status=status,
    )


__all__ = ["BenchmarkResult", "Summary", "summarize", "summarize_benchmark"]
