from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from src.learning.signals import (
    FEATURES,
    SignalPredictor,
    chronological_split,
    feature_frame,
    make_dataset,
    train_model,
)


def history(n=600):
    rng = np.random.default_rng(12)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return [
        {
            "timestamp": datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i),
            "open": float(c * 0.999),
            "high": float(c * 1.01),
            "low": float(c * 0.99),
            "close": float(c),
            "volume": float(1000 + i % 20),
        }
        for i, c in enumerate(close)
    ]


def test_features_do_not_use_future():
    bars = history()
    full = feature_frame(bars)
    prefix = feature_frame(bars[:100])
    np.testing.assert_allclose(
        full.iloc[99][FEATURES].astype(float), prefix.iloc[-1][FEATURES].astype(float)
    )


def test_label_and_global_purge():
    bars = history()
    data = make_dataset({"AAPL": bars, "MSFT": bars})
    train, test = chronological_split(data)
    assert train.label_end.max() < test.timestamp.min()
    first = data[data.symbol == "AAPL"].iloc[0]
    i = next(i for i, b in enumerate(bars) if b["timestamp"] == first.timestamp)
    assert first.net_return == pytest.approx(bars[i + 4]["close"] / bars[i + 1]["open"] - 1 - 0.001)


def test_roundtrip_and_unknown_symbol(tmp_path):
    bars = history()
    report = train_model({"AAPL": bars}, tmp_path)
    assert report["train_rows"] > report["test_rows"]
    predictor = SignalPredictor(tmp_path)
    prediction = predictor.predict("AAPL", bars)
    assert 0 <= prediction["probability_positive_net_return"] <= 1
    assert prediction["advisory_only"]
    assert predictor.predict("MSFT", bars)["status"] == "unsupported_symbol"
    assert predictor.predict("AAPL", bars[:2])["status"] == "insufficient_bars"


def test_invalid_prices_rejected():
    bars = history()
    bars[-1]["close"] = 0
    with pytest.raises(ValueError):
        feature_frame(bars)


def test_failed_validation_forces_abstain(tmp_path):
    bars = history()
    train_model({"AAPL": bars}, tmp_path)
    predictor = SignalPredictor(tmp_path)
    predictor.metadata["validation_passed"] = False

    class HighProbability:
        def predict(self, *args, **kwargs):
            return [0.99]

    predictor.model = HighProbability()
    result = predictor.predict("AAPL", bars)
    assert result["signal"] == "abstain"
    assert result["probability_positive_net_return"] == 0.99
