from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from src.research.models import Bar, LookaheadError
from src.research.spy_learning import (
    FEATURE_NAMES,
    SPYTrainingSample,
    extract_spy_features,
    fit_logistic,
    select_spy_model,
)
from src.research.strategies import ET


def _sample(index: int, target: int | None = None) -> SPYTrainingSample:
    target = index % 2 if target is None else target
    signal = datetime(2023, 1, 2, 15, tzinfo=UTC) + timedelta(days=index)
    features = (float(index), 0.1, -0.1, 0.01, 0.02, 0.015, 0.01, 0.2)
    net_return = Decimal("0.001") if target else Decimal("-0.001")
    return SPYTrainingSample(
        session_date=signal.date(),
        signal_at=signal,
        label_available_at=signal + timedelta(hours=6),
        features=features,
        entry_price=Decimal(100),
        exit_price=Decimal(100) * (Decimal(1) + net_return),
        net_return=net_return,
        target=target,
    )


def test_logistic_training_is_deterministic_and_learns_separating_feature():
    samples = tuple(_sample(index, int(index >= 20)) for index in range(40))
    first = fit_logistic(samples, l2=1.0)
    second = fit_logistic(samples, l2=1.0)

    assert first == second
    assert len(first.weights) == len(FEATURE_NAMES)
    assert first.probability(_sample(30, 1).features) > first.probability(_sample(2, 0).features)


def test_model_selection_uses_validation_and_requires_ten_trades():
    train = tuple(_sample(index, int(index >= 20)) for index in range(40))
    validation = tuple(_sample(index + 100, int(index >= 10)) for index in range(20))
    selection = select_spy_model(train, validation, epochs=100)

    assert selection is not None
    assert selection.validation_trades >= 10
    assert select_spy_model(train, validation[:9], epochs=100) is None


def test_feature_builder_rejects_future_history_before_warmup():
    current = Bar(
        symbol="SPY",
        start=datetime(2024, 1, 3, 9, 30, tzinfo=ET),
        end=datetime(2024, 1, 3, 10, 0, tzinfo=ET),
        open=Decimal(100),
        high=Decimal(102),
        low=Decimal(99),
        close=Decimal(101),
        volume=Decimal(1000),
        timeframe="30m",
    )
    future = Bar(
        symbol="SPY",
        start=current.end,
        end=current.end + timedelta(minutes=30),
        open=Decimal(101),
        high=Decimal(103),
        low=Decimal(100),
        close=Decimal(102),
        volume=Decimal(1000),
        timeframe="30m",
    )
    with pytest.raises(LookaheadError, match="future bars"):
        extract_spy_features(current, (current, future))
