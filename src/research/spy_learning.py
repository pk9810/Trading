"""Deterministic, dependency-free learning for the offline SPY replay.

The learned component is only a probability filter on the frozen published
first/last-half-hour long signal.  It has no broker, network, database, or runtime
configuration access and cannot persist or apply production trading rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from decimal import Decimal
from typing import Any

from .data import MarketData
from .models import (
    Bar,
    EntrySignal,
    ExitSignal,
    LookaheadError,
    MissingDataError,
    PositionView,
    Quote,
)
from .strategies import ET, SPYIntradayMomentumStrategy, StrategyContext

FEATURE_NAMES = (
    "previous_close_to_1000_return",
    "overnight_gap_return",
    "first_half_body_return",
    "first_half_range_fraction",
    "previous_daily_return",
    "previous_daily_range_fraction",
    "previous_five_day_return_volatility",
    "first_half_volume_log_ratio_20",
)
DEFAULT_L2_CANDIDATES = (0.1, 1.0, 10.0)
DEFAULT_THRESHOLDS = (0.0, 0.45, 0.5, 0.55, 0.6, 0.65)


def _float(value: Decimal) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite SPY feature input")
    return result


def extract_spy_features(current: Bar, history: tuple[Bar, ...]) -> tuple[float, ...] | None:
    """Construct features visible at 10:00 ET, or return ``None`` during warmup."""
    if current.symbol != "SPY" or current.timeframe != "30m":
        return None
    if current.start.astimezone(ET).time() != time(9, 30) or current.end.astimezone(ET).time() != time(10):
        return None
    if not history or history[-1] != current or any(bar.end > current.end for bar in history):
        raise LookaheadError("SPY feature history contains incomplete or future bars")

    daily = [bar for bar in history if bar.symbol == "SPY" and bar.timeframe == "1d"]
    prior_first_half = [
        bar
        for bar in history
        if bar.symbol == "SPY"
        and bar.timeframe == "30m"
        and bar.end < current.end
        and bar.start.astimezone(ET).time() == time(9, 30)
        and bar.end.astimezone(ET).time() == time(10)
    ]
    if len(daily) < 6 or len(prior_first_half) < 20:
        return None
    previous = daily[-1]
    if previous.end >= current.start:
        raise LookaheadError("current-session daily bar cannot be a 10:00 feature")
    daily_returns = [
        _float(later.close / earlier.close - Decimal(1))
        for earlier, later in zip(daily[-6:-1], daily[-5:], strict=True)
    ]
    previous_volume = prior_first_half[-20:]
    average_volume = sum((_float(bar.volume) for bar in previous_volume), 0.0) / 20.0
    current_open = _float(current.open)
    previous_open = _float(previous.open)
    if current_open <= 0 or previous_open <= 0 or average_volume < 0:
        raise ValueError("invalid SPY feature denominator")
    volatility = math.sqrt(sum(value * value for value in daily_returns) / len(daily_returns))
    values = (
        _float(current.close / previous.close - Decimal(1)),
        _float(current.open / previous.close - Decimal(1)),
        _float(current.close / current.open - Decimal(1)),
        _float((current.high - current.low) / current.open),
        _float(previous.close / daily[-2].close - Decimal(1)),
        _float((previous.high - previous.low) / previous.open),
        volatility,
        math.log((_float(current.volume) + 1.0) / (average_volume + 1.0)),
    )
    if len(values) != len(FEATURE_NAMES) or not all(math.isfinite(value) for value in values):
        raise ValueError("invalid SPY feature vector")
    return values


@dataclass(frozen=True, slots=True)
class SPYTrainingSample:
    session_date: Any
    signal_at: datetime
    label_available_at: datetime
    features: tuple[float, ...]
    entry_price: Decimal
    exit_price: Decimal
    net_return: Decimal
    target: int

    def __post_init__(self) -> None:
        if len(self.features) != len(FEATURE_NAMES) or not all(
            math.isfinite(value) for value in self.features
        ):
            raise ValueError("invalid training features")
        if self.target not in {0, 1}:
            raise ValueError("training target must be binary")
        if self.label_available_at <= self.signal_at:
            raise LookaheadError("training label must become available after its signal")


def build_spy_samples(data: MarketData, *, slippage_bps: Decimal = Decimal(1)) -> tuple[SPYTrainingSample, ...]:
    """Create one cost-adjusted label per eligible positive-signal full session."""
    if slippage_bps < 0 or slippage_bps >= 10000:
        raise ValueError("invalid slippage")
    slip = slippage_bps / Decimal(10000)
    bars_by_session: dict[Any, list[Bar]] = {}
    quotes_by_session: dict[Any, list[Quote]] = {}
    for bar in data.bars:
        if bar.symbol == "SPY":
            bars_by_session.setdefault(bar.start.astimezone(ET).date(), []).append(bar)
    for quote in data.quotes:
        if quote.symbol == "SPY":
            quotes_by_session.setdefault(quote.timestamp.astimezone(ET).date(), []).append(quote)

    samples = []
    for session in sorted(data.sessions, key=lambda item: (item.session_date, item.symbol)):
        if session.symbol != "SPY" or session.close_at - session.open_at != timedelta(hours=6, minutes=30):
            continue
        day_bars = bars_by_session.get(session.session_date, [])
        first = [
            bar
            for bar in day_bars
            if bar.timeframe == "30m" and bar.start == session.open_at and bar.end.astimezone(ET).time() == time(10)
        ]
        if len(first) != 1:
            raise MissingDataError(f"exact SPY first-half-hour bar required for {session.session_date}")
        current = first[0]
        previous_session = data.previous_session("SPY", session.session_date)
        if previous_session is None:
            continue
        previous_daily = [
            bar
            for bar in bars_by_session.get(previous_session.session_date, [])
            if bar.timeframe == "1d" and bar.start == previous_session.open_at and bar.end == previous_session.close_at
        ]
        if len(previous_daily) != 1:
            raise MissingDataError(f"exact previous daily SPY bar required for {session.session_date}")
        if current.close <= previous_daily[0].close:
            continue

        day_quotes = sorted(quotes_by_session.get(session.session_date, []), key=lambda item: item.timestamp)
        not_before = datetime.combine(session.session_date, time(15, 30, 1), tzinfo=ET)
        entry_candidates = [
            quote for quote in day_quotes if not_before <= quote.timestamp < not_before + timedelta(minutes=1)
        ]
        close_candidates = [quote for quote in day_quotes if quote.timestamp <= session.close_at]
        if not entry_candidates or not close_candidates:
            raise MissingDataError(f"actual entry/close quotes required for positive SPY signal {session.session_date}")
        history = data.bars_until("SPY", current.end)
        features = extract_spy_features(current, history)
        if features is None:
            continue
        entry_quote = entry_candidates[0]
        exit_quote = close_candidates[-1]
        if exit_quote.timestamp <= entry_quote.timestamp:
            raise MissingDataError(f"close quote must follow entry quote for {session.session_date}")
        entry = entry_quote.ask * (Decimal(1) + slip)
        exit_price = exit_quote.bid * (Decimal(1) - slip)
        net_return = (exit_price - entry) / entry
        samples.append(
            SPYTrainingSample(
                session_date=session.session_date,
                signal_at=current.end,
                label_available_at=exit_quote.timestamp,
                features=features,
                entry_price=entry,
                exit_price=exit_price,
                net_return=net_return,
                target=int(net_return > 0),
            )
        )
    return tuple(samples)


@dataclass(frozen=True, slots=True)
class SPYLogisticModel:
    weights: tuple[float, ...]
    bias: float
    means: tuple[float, ...]
    scales: tuple[float, ...]
    l2: float
    epochs: int

    def __post_init__(self) -> None:
        dimensions = len(FEATURE_NAMES)
        if len(self.weights) != dimensions or len(self.means) != dimensions or len(self.scales) != dimensions:
            raise ValueError("logistic model dimensions do not match feature schema")
        if not all(math.isfinite(value) for value in self.weights + self.means + self.scales + (self.bias, self.l2)):
            raise ValueError("logistic model parameters must be finite")
        if any(value <= 0 for value in self.scales) or self.l2 <= 0 or self.epochs < 1:
            raise ValueError("invalid logistic model regularization or scaling")

    def probability(self, features: tuple[float, ...]) -> float:
        if len(features) != len(FEATURE_NAMES):
            raise ValueError("feature dimensions do not match model")
        score = self.bias + sum(
            weight * ((value - mean) / scale)
            for weight, value, mean, scale in zip(self.weights, features, self.means, self.scales, strict=True)
        )
        if score >= 0:
            return 1.0 / (1.0 + math.exp(-min(score, 700.0)))
        exponential = math.exp(max(score, -700.0))
        return exponential / (1.0 + exponential)

    def config(self) -> dict[str, Any]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "weights": list(self.weights),
            "bias": self.bias,
            "means": list(self.means),
            "scales": list(self.scales),
            "l2": self.l2,
            "epochs": self.epochs,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> SPYLogisticModel:
        if tuple(config.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError("model feature schema mismatch")
        return cls(
            weights=tuple(float(value) for value in config["weights"]),
            bias=float(config["bias"]),
            means=tuple(float(value) for value in config["means"]),
            scales=tuple(float(value) for value in config["scales"]),
            l2=float(config["l2"]),
            epochs=int(config["epochs"]),
        )


def fit_logistic(
    samples: tuple[SPYTrainingSample, ...],
    *,
    l2: float,
    epochs: int = 400,
    learning_rate: float = 0.05,
) -> SPYLogisticModel:
    """Fit full-batch Adam logistic regression with deterministic zero initialization."""
    if len(samples) < 20 or len({sample.target for sample in samples}) < 2:
        raise ValueError("at least 20 samples and both outcome classes are required")
    if l2 <= 0 or epochs < 1 or learning_rate <= 0:
        raise ValueError("invalid optimizer configuration")
    dimensions = len(FEATURE_NAMES)
    means = tuple(sum(sample.features[j] for sample in samples) / len(samples) for j in range(dimensions))
    scales = tuple(
        max(
            1e-6,
            math.sqrt(sum((sample.features[j] - means[j]) ** 2 for sample in samples) / len(samples)),
        )
        for j in range(dimensions)
    )
    normalized = [
        tuple((value - mean) / scale for value, mean, scale in zip(sample.features, means, scales, strict=True))
        for sample in samples
    ]
    weights = [0.0] * dimensions
    bias = 0.0
    first_moment = [0.0] * (dimensions + 1)
    second_moment = [0.0] * (dimensions + 1)
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    count = float(len(samples))
    for epoch in range(1, epochs + 1):
        gradients = [0.0] * (dimensions + 1)
        for sample, features in zip(samples, normalized, strict=True):
            score = bias + sum(weight * value for weight, value in zip(weights, features, strict=True))
            probability = 1.0 / (1.0 + math.exp(-max(-700.0, min(700.0, score))))
            error = (probability - sample.target) / count
            for j, value in enumerate(features):
                gradients[j] += error * value
            gradients[-1] += error
        for j in range(dimensions):
            gradients[j] += l2 * weights[j] / count
        for j, gradient in enumerate(gradients):
            first_moment[j] = beta1 * first_moment[j] + (1.0 - beta1) * gradient
            second_moment[j] = beta2 * second_moment[j] + (1.0 - beta2) * gradient * gradient
            corrected_first = first_moment[j] / (1.0 - beta1**epoch)
            corrected_second = second_moment[j] / (1.0 - beta2**epoch)
            update = learning_rate * corrected_first / (math.sqrt(corrected_second) + epsilon)
            if j == dimensions:
                bias -= update
            else:
                weights[j] -= update
    return SPYLogisticModel(tuple(weights), bias, means, scales, float(l2), epochs)


@dataclass(frozen=True, slots=True)
class SPYModelSelection:
    model: SPYLogisticModel
    threshold: float
    validation_trades: int
    validation_mean_return: float
    validation_objective: float

    def config(self) -> dict[str, Any]:
        return {
            "model": self.model.config(),
            "threshold": self.threshold,
            "validation_trades": self.validation_trades,
            "validation_mean_return": self.validation_mean_return,
            "validation_objective": self.validation_objective,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> SPYModelSelection:
        return cls(
            model=SPYLogisticModel.from_config(config["model"]),
            threshold=float(config["threshold"]),
            validation_trades=int(config["validation_trades"]),
            validation_mean_return=float(config["validation_mean_return"]),
            validation_objective=float(config["validation_objective"]),
        )


def _validation_choice(
    model: SPYLogisticModel,
    validation: tuple[SPYTrainingSample, ...],
    threshold: float,
) -> SPYModelSelection | None:
    chosen = [sample for sample in validation if model.probability(sample.features) >= threshold]
    if len(chosen) < 10:
        return None
    returns = [float(sample.net_return) for sample in chosen]
    mean = sum(returns) / len(returns)
    variance = sum((value - mean) ** 2 for value in returns) / max(1, len(returns) - 1)
    standard_error = math.sqrt(variance / len(returns))
    return SPYModelSelection(model, threshold, len(chosen), mean, mean - standard_error)


def select_spy_model(
    train: tuple[SPYTrainingSample, ...],
    validation: tuple[SPYTrainingSample, ...],
    *,
    l2_candidates: tuple[float, ...] = DEFAULT_L2_CANDIDATES,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    epochs: int = 400,
) -> SPYModelSelection | None:
    """Select by validation mean return minus one standard error, never test data."""
    choices = []
    for l2 in l2_candidates:
        model = fit_logistic(train, l2=l2, epochs=epochs)
        for threshold in thresholds:
            choice = _validation_choice(model, validation, threshold)
            if choice is not None:
                choices.append(choice)
    if not choices:
        return None
    return max(
        choices,
        key=lambda choice: (
            choice.validation_objective,
            choice.validation_trades,
            -choice.threshold,
            -choice.model.l2,
        ),
    )


@dataclass(frozen=True, slots=True)
class LearnedSPYIntradayStrategy:
    """Frozen logistic filter wrapped around the published SPY replay strategy."""

    selection: SPYModelSelection
    name: str = "spy-logistic-filtered-intraday-momentum"
    version: str = "1.0.0"

    def __post_init__(self) -> None:
        if not 0 <= self.selection.threshold <= 1:
            raise ValueError("probability threshold must be between zero and one")

    def on_bar(self, bar: Bar, context: StrategyContext) -> EntrySignal | None:
        baseline = SPYIntradayMomentumStrategy().on_bar(bar, context)
        if baseline is None:
            return None
        history = context.completed_bars("SPY")
        features = extract_spy_features(bar, history)
        if features is None or self.selection.model.probability(features) < self.selection.threshold:
            return None
        return EntrySignal(
            symbol=baseline.symbol,
            signal_at=baseline.signal_at,
            quantity=baseline.quantity,
            stop=baseline.stop,
            target=baseline.target,
            not_before=baseline.not_before,
            expires_at=baseline.expires_at,
            direction=baseline.direction,
            exit_at_session_close=baseline.exit_at_session_close,
            reason="spy_logistic_probability_filter",
        )

    def on_quote(
        self, quote: Quote, position: PositionView, context: StrategyContext
    ) -> ExitSignal | None:
        return None


__all__ = [
    "DEFAULT_L2_CANDIDATES",
    "DEFAULT_THRESHOLDS",
    "FEATURE_NAMES",
    "LearnedSPYIntradayStrategy",
    "SPYLogisticModel",
    "SPYModelSelection",
    "SPYTrainingSample",
    "build_spy_samples",
    "extract_spy_features",
    "fit_logistic",
    "select_spy_model",
]
