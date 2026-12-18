"""Two-stage chronological training and one-shot holdout evaluation for SPY research."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.research.data import load_market_data
from src.research.engine import replay
from src.research.models import ReplayConfig, canonical_record_bytes
from src.research.spy_learning import (
    DEFAULT_L2_CANDIDATES,
    DEFAULT_THRESHOLDS,
    LearnedSPYIntradayStrategy,
    SPYModelSelection,
    SPYTrainingSample,
    build_spy_samples,
    select_spy_model,
)
from src.research.strategies import ET, SPYIntradayMomentumStrategy
from src.research.walkforward import (
    add_months,
    create_experiment_lineage,
    generate_walk_forward_folds,
    manifest_fingerprint,
    seal_holdout,
)

DEFAULT_HOLDOUT_START = date(2024, 12, 18)
DEFAULT_HOLDOUT_END = date(2026, 12, 18)
INITIAL_CASH = Decimal(100000)
SLIPPAGE_BPS = Decimal(1)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _serialize(value: Any) -> Any:
    return json.loads(canonical_record_bytes([value]))[0]


def _write_immutable(path: Path, value: Any) -> bytes:
    payload = _json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite changed experiment artifact: {path}")
        return payload
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return payload


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _midnight(day: date) -> datetime:
    return datetime.combine(day, time(), tzinfo=ET)


def _window(samples: tuple[SPYTrainingSample, ...], start: date, end: date) -> tuple[SPYTrainingSample, ...]:
    start_at, end_at = _midnight(start), _midnight(end)
    return tuple(
        sample
        for sample in samples
        if sample.signal_at >= start_at and sample.label_available_at < end_at
    )


def _source_digest() -> str:
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / "src/research/spy_learning.py",
        root / "src/research/strategies.py",
        root / "src/research/engine.py",
        root / "src/research/walkforward.py",
        root / "src/learning/spy_walkforward.py",
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _code_revision() -> str:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = "unknown"
    return f"{revision}+sources-{_source_digest()[:16]}"


def _seal_path(manifest_path: Path, start: date, end: date) -> Path:
    fingerprint = _sha(manifest_path.read_bytes())[:16]
    return manifest_path.parent.parent / "holdout-seals" / f"{fingerprint}-{start}-{end}.json"


def _load_or_create_seal(manifest_path: Path, data: Any, start: date, end: date) -> Any:
    path = _seal_path(manifest_path, start, end)
    if path.exists():
        document = _read(path)
        if document["start"] != start.isoformat() or document["end"] != end.isoformat():
            raise ValueError("holdout seal dates do not match request")
        from src.research.walkforward import SealedHoldout

        seal = SealedHoldout(
            start=date.fromisoformat(document["start"]),
            end=date.fromisoformat(document["end"]),
            sealed_at=datetime.fromisoformat(document["sealed_at"]),
            data_manifest_sha256=document["data_manifest_sha256"],
            seal_sha256=document["seal_sha256"],
        )
        if not seal.verify() or seal.data_manifest_sha256 != manifest_fingerprint(data.manifest):
            raise ValueError("persisted holdout seal is invalid for this dataset")
        return seal
    seal = seal_holdout(start, end, datetime.now().astimezone(), data.manifest)
    _write_immutable(path, _serialize(seal))
    return seal


def _ledger_directory(manifest_path: Path, seal_sha256: str) -> Path:
    return manifest_path.parent.parent / "holdout-evaluations" / seal_sha256


def _assert_holdout_unused(manifest_path: Path, seal_sha256: str, experiment_id: str) -> None:
    ledger = _ledger_directory(manifest_path, seal_sha256)
    for name in ("started.json", "completed.json"):
        path = ledger / name
        if path.exists() and _read(path)["experiment_id"] != experiment_id:
            raise RuntimeError("this sealed holdout was already used by a different experiment")


def _replay_config(start: date, end: date, *, benchmark: str = "NONE") -> ReplayConfig:
    return ReplayConfig(
        start=_midnight(start),
        end=_midnight(end),
        as_of=_midnight(end),
        initial_cash=INITIAL_CASH,
        slippage_bps=SLIPPAGE_BPS,
        fee_per_fill=Decimal(0),
        benchmark=benchmark,
        minimum_trades=30,
        minimum_days=252,
    )


def _result_payload(data: Any, strategy: Any, start: date, end: date, *, benchmark: str = "NONE") -> Any:
    result = replay(data, strategy, _replay_config(start, end, benchmark=benchmark))
    return _serialize(result)


def _trade_aggregate(fold_documents: list[dict[str, Any]], key: str) -> dict[str, Any]:
    trades = []
    statuses = []
    daily_observations = 0
    for document in fold_documents:
        result = document.get(key)
        if result is None:
            continue
        trades.extend(result["closed_trades"])
        statuses.append(result["summary"]["status"])
        daily_observations += sum(point["equity"] is not None for point in result["daily_equity"])
    net = sum((Decimal(trade["net_pnl"]) for trade in trades), Decimal(0))
    gross_profit = sum((Decimal(trade["net_pnl"]) for trade in trades if Decimal(trade["net_pnl"]) > 0), Decimal(0))
    gross_loss = -sum((Decimal(trade["net_pnl"]) for trade in trades if Decimal(trade["net_pnl"]) < 0), Decimal(0))
    return {
        "closed_trades": len(trades),
        "complete_daily_observations": daily_observations,
        "wins": sum(Decimal(trade["net_pnl"]) > 0 for trade in trades),
        "win_rate_pct": str(Decimal(100) * sum(Decimal(trade["net_pnl"]) > 0 for trade in trades) / len(trades)) if trades else None,
        "net_pnl_one_share_per_trade": str(net),
        "profit_factor": str(gross_profit / gross_loss) if gross_loss > 0 else None,
        "fold_statuses": statuses,
        "interpretation": "trade-level development evidence across chronological test windows; not a compounded portfolio return",
    }


def _fold_document(
    data: Any,
    samples: tuple[SPYTrainingSample, ...],
    fold: Any,
    epochs: int,
) -> dict[str, Any]:
    train = _window(samples, fold.train_start, fold.train_end)
    validation = _window(samples, fold.validation_start, fold.validation_end)
    document: dict[str, Any] = {
        "fold": _serialize(fold),
        "train_samples": len(train),
        "validation_samples": len(validation),
        "baseline": _result_payload(data, SPYIntradayMomentumStrategy(), fold.test_start, fold.test_end),
    }
    selection = None
    if len(train) >= 20 and len({sample.target for sample in train}) == 2:
        selection = select_spy_model(train, validation, epochs=epochs)
    if selection is None:
        document.update(
            {
                "status": "insufficient_training_or_validation_evidence",
                "selection": None,
                "learned": None,
            }
        )
        return document
    document.update(
        {
            "status": "evaluated_out_of_sample",
            "selection": selection.config(),
            "learned": _result_payload(
                data, LearnedSPYIntradayStrategy(selection), fold.test_start, fold.test_end
            ),
        }
    )
    return document


def prepare_experiment(args: argparse.Namespace) -> Path:
    manifest_path = args.manifest.resolve()
    data = load_market_data(manifest_path)
    interval = _read(manifest_path)["interval"]
    dataset_start = date.fromisoformat(interval["start"])
    dataset_end = date.fromisoformat(interval["end_exclusive"])
    if not dataset_start < args.holdout_start < args.holdout_end <= dataset_end:
        raise ValueError("holdout must be a terminal interval inside the dataset")

    seal = _load_or_create_seal(manifest_path, data, args.holdout_start, args.holdout_end)
    folds = generate_walk_forward_folds(dataset_start, args.holdout_start, seal)
    if not folds:
        raise ValueError("dataset is too short for walk-forward folds")
    config = {
        "model": "binary logistic regression filtered positive first-half-hour SPY signal",
        "feature_schema": "spy_learning.FEATURE_NAMES",
        "l2_candidates": list(DEFAULT_L2_CANDIDATES),
        "threshold_candidates": list(DEFAULT_THRESHOLDS),
        "epochs": args.epochs,
        "minimum_validation_trades": 10,
        "validation_objective": "mean cost-adjusted return minus one standard error",
        "quantity": "1",
        "initial_cash": str(INITIAL_CASH),
        "slippage_bps": str(SLIPPAGE_BPS),
        "fee_per_fill": "0",
        "development_start": dataset_start.isoformat(),
        "holdout_start": args.holdout_start.isoformat(),
        "holdout_end_exclusive": args.holdout_end.isoformat(),
    }
    lineage = create_experiment_lineage(
        strategy_name="spy-logistic-filtered-intraday-momentum",
        strategy_version="1.0.0",
        created_at=seal.sealed_at,
        code_revision=_code_revision(),
        manifest=data.manifest,
        config=config,
        folds=folds,
        holdout=seal,
    )
    _assert_holdout_unused(manifest_path, seal.seal_sha256, lineage.experiment_id)
    run_directory = args.output_root.resolve() / lineage.experiment_id
    metadata_path = run_directory / "experiment.json"
    metadata = {
        "format": "spy-walk-forward-experiment-v1",
        "manifest_path": str(manifest_path),
        "manifest_file_sha256": _sha(manifest_path.read_bytes()),
        "source_digest": _source_digest(),
        "lineage": _serialize(lineage),
        "holdout": _serialize(seal),
        "config": config,
        "folds": _serialize(folds),
        "status": "development_holdout_untouched",
    }
    _write_immutable(metadata_path, metadata)
    report_path = run_directory / "development.json"
    if report_path.exists():
        print(json.dumps({"experiment": str(run_directory), "status": "development_already_complete"}))
        return run_directory

    samples = build_spy_samples(data, slippage_bps=SLIPPAGE_BPS)
    fold_documents = []
    for fold in folds:
        fold_path = run_directory / "folds" / f"{fold.fold_id}.json"
        if fold_path.exists():
            document = _read(fold_path)
            if document["fold"] != _serialize(fold):
                raise ValueError(f"cached fold metadata mismatch: {fold.fold_id}")
        else:
            document = _fold_document(data, samples, fold, args.epochs)
            _write_immutable(fold_path, document)
        fold_documents.append(document)
        print(
            json.dumps(
                {
                    "fold": fold.fold_id,
                    "status": document["status"],
                    "learned_test_trades": len(document["learned"]["closed_trades"]) if document["learned"] else 0,
                    "baseline_test_trades": len(document["baseline"]["closed_trades"]),
                }
            ),
            flush=True,
        )

    validation_end = args.holdout_start - timedelta(days=1)
    validation_start = add_months(validation_end, -3)
    train_end = validation_start - timedelta(days=1)
    train_start = add_months(train_end, -12)
    final_train = _window(samples, train_start, train_end)
    final_validation = _window(samples, validation_start, validation_end)
    final_selection = select_spy_model(final_train, final_validation, epochs=args.epochs)
    if final_selection is None:
        raise RuntimeError("insufficient development evidence to freeze a terminal-holdout model")
    model_document = {
        "status": "frozen_before_terminal_holdout",
        "train_window": {"start": train_start.isoformat(), "end_exclusive": train_end.isoformat()},
        "validation_window": {"start": validation_start.isoformat(), "end_exclusive": validation_end.isoformat()},
        "train_samples": len(final_train),
        "validation_samples": len(final_validation),
        "train_samples_sha256": _sha(canonical_record_bytes(list(final_train))),
        "validation_samples_sha256": _sha(canonical_record_bytes(list(final_validation))),
        "selection": final_selection.config(),
    }
    model_bytes = _write_immutable(run_directory / "holdout-model.json", model_document)
    fold_references = [
        {
            "fold_id": document["fold"]["fold_id"],
            "path": f"folds/{document['fold']['fold_id']}.json",
            "sha256": _sha((run_directory / "folds" / f"{document['fold']['fold_id']}.json").read_bytes()),
            "status": document["status"],
        }
        for document in fold_documents
    ]
    development = {
        "format": "spy-development-report-v1",
        "experiment_id": lineage.experiment_id,
        "status": "development_complete_holdout_untouched",
        "eligible_training_samples": len(samples),
        "folds": fold_references,
        "learned_out_of_sample": _trade_aggregate(fold_documents, "learned"),
        "baseline_out_of_sample": _trade_aggregate(fold_documents, "baseline"),
        "holdout_model": {"path": "holdout-model.json", "sha256": _sha(model_bytes)},
        "deployment_eligible": False,
        "next_step": "evaluate-holdout may be run once for this sealed holdout and experiment",
    }
    _write_immutable(report_path, development)
    print(json.dumps({"experiment": str(run_directory), "status": development["status"], "folds": len(folds)}))
    return run_directory


def evaluate_holdout(args: argparse.Namespace) -> Path:
    run_directory = args.experiment.resolve()
    metadata = _read(run_directory / "experiment.json")
    if metadata["source_digest"] != _source_digest():
        raise RuntimeError("research source changed after the experiment was frozen")
    manifest_path = Path(metadata["manifest_path"])
    if _sha(manifest_path.read_bytes()) != metadata["manifest_file_sha256"]:
        raise RuntimeError("dataset manifest changed after the experiment was frozen")
    data = load_market_data(manifest_path)
    if manifest_fingerprint(data.manifest) != metadata["lineage"]["data_manifest_sha256"]:
        raise RuntimeError("normalized dataset lineage mismatch")
    development_path = run_directory / "development.json"
    if not development_path.exists():
        raise RuntimeError("development stage is not complete")
    experiment_id = metadata["lineage"]["experiment_id"]
    seal_sha256 = metadata["holdout"]["seal_sha256"]
    ledger = _ledger_directory(manifest_path, seal_sha256)
    _assert_holdout_unused(manifest_path, seal_sha256, experiment_id)
    report_path = run_directory / "holdout.json"
    completed_path = ledger / "completed.json"
    if completed_path.exists():
        completed = _read(completed_path)
        if _sha(report_path.read_bytes()) != completed["report_sha256"]:
            raise RuntimeError("holdout ledger does not match the retained report")
        print(json.dumps({"experiment": str(run_directory), "status": "holdout_already_evaluated"}))
        return report_path
    started = {
        "format": "sealed-holdout-evaluation-v1",
        "experiment_id": experiment_id,
        "seal_sha256": seal_sha256,
        "development_report_sha256": _sha(development_path.read_bytes()),
        "status": "started",
    }
    _write_immutable(ledger / "started.json", started)

    if not report_path.exists():
        model_path = run_directory / "holdout-model.json"
        model_document = _read(model_path)
        development = _read(development_path)
        if _sha(model_path.read_bytes()) != development["holdout_model"]["sha256"]:
            raise RuntimeError("frozen holdout model checksum mismatch")
        selection = SPYModelSelection.from_config(model_document["selection"])
        start = date.fromisoformat(metadata["holdout"]["start"])
        end = date.fromisoformat(metadata["holdout"]["end"])
        learned = _result_payload(
            data, LearnedSPYIntradayStrategy(selection), start, end, benchmark="SPY"
        )
        baseline = _result_payload(data, SPYIntradayMomentumStrategy(), start, end, benchmark="SPY")
        sample_status = (
            "out_of_sample_minimum_sample_met_research_only"
            if learned["summary"]["status"] == "ok"
            else "insufficient_evidence"
        )
        report = {
            "format": "spy-terminal-holdout-report-v1",
            "experiment_id": experiment_id,
            "seal_sha256": seal_sha256,
            "development_report_sha256": started["development_report_sha256"],
            "frozen_model_sha256": _sha(model_path.read_bytes()),
            "sample_status": sample_status,
            "learned": learned,
            "baseline": baseline,
            "deployment_eligible": False,
            "production_rules_changed": False,
            "conclusion": "One sealed study cannot establish durable profitability or live execution parity; no automatic strategy promotion is permitted.",
        }
        _write_immutable(report_path, report)
    completed = {
        **started,
        "status": "completed",
        "report_path": str(report_path),
        "report_sha256": _sha(report_path.read_bytes()),
    }
    _write_immutable(completed_path, completed)
    report = _read(report_path)
    print(
        json.dumps(
            {
                "experiment": str(run_directory),
                "sample_status": report["sample_status"],
                "learned_trades": len(report["learned"]["closed_trades"]),
                "baseline_trades": len(report["baseline"]["closed_trades"]),
                "deployment_eligible": False,
            }
        )
    )
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="seal holdout and run development folds only")
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--output-root", type=Path, default=Path(".local/research/experiments"))
    prepare.add_argument("--holdout-start", type=date.fromisoformat, default=DEFAULT_HOLDOUT_START)
    prepare.add_argument("--holdout-end", type=date.fromisoformat, default=DEFAULT_HOLDOUT_END)
    prepare.add_argument("--epochs", type=int, default=400)
    evaluate = subparsers.add_parser("evaluate-holdout", help="evaluate the frozen model once")
    evaluate.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.epochs < 1:
            parser.error("epochs must be positive")
        prepare_experiment(args)
    else:
        evaluate_holdout(args)


if __name__ == "__main__":
    main()
