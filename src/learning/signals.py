"""Small CPU LightGBM model with purged chronological evaluation.

Labels are next-bar open to four-bars-ahead close returns after assumed costs.
Inference is advisory in paper mode; it cannot change orders or risk limits.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "return_1",
    "return_4",
    "return_12",
    "volatility_20",
    "ma_gap_20",
    "range_pct",
    "volume_ratio",
]
HORIZON = 4


def feature_frame(bars) -> pd.DataFrame:
    frame = pd.DataFrame([b.model_dump() if hasattr(b, "model_dump") else b for b in bars])
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    cols = ["open", "high", "low", "close", "volume"]
    frame[cols] = frame[cols].apply(pd.to_numeric, errors="raise")
    if (
        not np.isfinite(frame[cols].to_numpy()).all()
        or (frame[cols[:4]] <= 0).any().any()
        or (frame.volume < 0).any()
    ):
        raise ValueError("Invalid OHLCV data")
    close = frame.close
    for lag in (1, 4, 12):
        frame[f"return_{lag}"] = close.pct_change(lag)
    frame["volatility_20"] = close.pct_change().rolling(20).std()
    frame["ma_gap_20"] = close / close.rolling(20).mean() - 1
    frame["range_pct"] = (frame.high - frame.low) / close
    frame["volume_ratio"] = frame.volume / frame.volume.rolling(20).mean().replace(0, np.nan)
    return frame.replace([np.inf, -np.inf], np.nan)


def make_dataset(histories: dict, cost_bps: float = 10) -> pd.DataFrame:
    rows = []
    for symbol, bars in histories.items():
        f = feature_frame(bars)
        if len(f) < 30:
            continue
        f["net_return"] = f.close.shift(-HORIZON) / f.open.shift(-1) - 1 - cost_bps / 10000
        f["label_end"] = f.timestamp.shift(-HORIZON)
        f["symbol"] = symbol
        f = f.dropna(subset=FEATURES + ["net_return", "label_end"])
        f["target"] = (f.net_return > 0).astype(int)
        rows.append(f)
    if not rows:
        raise ValueError("Not enough real history")
    return pd.concat(rows, ignore_index=True).sort_values("timestamp")


def chronological_split(frame):
    times = sorted(frame.timestamp.unique())
    if len(times) < 100:
        raise ValueError("Need at least 100 distinct feature timestamps")
    cutoff = times[int(len(times) * 0.8)]
    train = frame[frame.label_end < cutoff]
    test = frame[frame.timestamp >= cutoff]
    if len(train) < 200 or len(test) < 50 or train.target.nunique() < 2:
        raise ValueError("Insufficient train/test rows or target classes")
    return train, test


def train_model(histories, output: Path, cost_bps: float = 10):
    import lightgbm as lgb
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    frame = make_dataset(histories, cost_bps)
    train, test = chronological_split(frame)
    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.04,
        min_child_samples=40,
        reg_lambda=2,
        n_jobs=2,
        random_state=42,
        verbosity=-1,
    )
    model.fit(train[FEATURES], train.target)
    probability = model.predict_proba(test[FEATURES])[:, 1]
    baseline = np.full(len(test), train.target.mean())
    chosen = probability >= 0.6
    momentum = test.return_4.to_numpy() > 0
    report = {
        "version": 1,
        "features": FEATURES,
        "horizon_bars": HORIZON,
        "timeframe": "1H",
        "cost_bps": cost_bps,
        "mode": "paper_advisory",
        "created_at": datetime.now(UTC).isoformat(),
        "symbols": sorted(histories),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_last_label": str(train.label_end.max()),
        "test_start": str(test.timestamp.min()),
        "test_end": str(test.timestamp.max()),
        "brier": float(brier_score_loss(test.target, probability)),
        "baseline_brier": float(brier_score_loss(test.target, baseline)),
        "log_loss": float(log_loss(test.target, probability, labels=[0, 1])),
        "auc": float(roc_auc_score(test.target, probability))
        if test.target.nunique() == 2
        else None,
        "signals_at_060": int(chosen.sum()),
        "mean_signal_net_return": float(test.net_return[chosen].mean()) if chosen.any() else None,
        "momentum_mean_net_return": float(test.net_return[momentum].mean())
        if momentum.any()
        else None,
        "note": "Overlapping hypothetical returns; not a portfolio backtest or evidence of profitability.",
    }
    report["validation_passed"] = bool(
        report["brier"] < report["baseline_brier"]
        and report["signals_at_060"] >= 30
        and (report["mean_signal_net_return"] or 0) > 0
    )
    output.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(output / "model.txt"))
    (output / "metadata.json").write_text(json.dumps(report, indent=2))
    return report


class SignalPredictor:
    def __init__(self, directory):
        import lightgbm as lgb

        directory = Path(directory)
        self.metadata = json.loads((directory / "metadata.json").read_text())
        if self.metadata.get("features") != FEATURES or self.metadata.get("version") != 1:
            raise ValueError("Unsupported signal model schema")
        self.model = lgb.Booster(model_file=str(directory / "model.txt"))

    def predict(self, symbol, bars):
        if symbol not in self.metadata["symbols"]:
            return {"status": "unsupported_symbol", "advisory_only": True}
        f = feature_frame(bars)
        if f.empty or f.iloc[-1][FEATURES].isna().any():
            return {"status": "insufficient_bars", "advisory_only": True}
        probability = float(self.model.predict(f.iloc[-1:][FEATURES], num_threads=2)[0])
        return {
            "status": "ok",
            "probability_positive_net_return": probability,
            "signal": "long_candidate"
            if probability >= 0.6 and self.metadata.get("validation_passed")
            else "abstain",
            "validation_passed": bool(self.metadata.get("validation_passed")),
            "horizon_bars": HORIZON,
            "cost_bps": self.metadata["cost_bps"],
            "advisory_only": True,
            "bar_timestamp": f.iloc[-1].timestamp.isoformat(),
        }


def completed_bars(bars):
    cutoff = datetime.now(UTC) - timedelta(hours=1)
    return [b for b in bars if b.timestamp <= cutoff]


async def fetch_history(symbols, days):
    from src.markets.alpaca.adapter import AlpacaAdapter

    adapter = AlpacaAdapter()
    try:
        return {
            symbol: completed_bars(await adapter.get_bars_history(symbol, days=days, limit=10000))
            for symbol in symbols
        }
    finally:
        await adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="AAPL,MSFT,NVDA,AMZN,GOOGL")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--output", type=Path, default=Path("models/lightgbm"))
    parser.add_argument("--cost-bps", type=float, default=10)
    args = parser.parse_args()
    if args.cost_bps < 0:
        parser.error("cost-bps must be nonnegative")
    histories = asyncio.run(fetch_history(args.symbols.split(","), args.days))
    print(json.dumps(train_model(histories, args.output, args.cost_bps), indent=2))


if __name__ == "__main__":
    main()
