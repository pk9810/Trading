"""Purged chronological folds and sealed experiment lineage."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from .models import DataManifest, ResearchDataError, canonical_record_bytes, require_aware

TRAIN_MONTHS = 12
VALIDATION_MONTHS = 3
TEST_MONTHS = 3
ROLL_MONTHS = 3


def add_months(value: date, months: int) -> date:
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    # All replay windows start on the first day by default.  Clamp for explicit
    # month-end starts without relying on a third-party date dependency.
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    last_day = (next_month - timedelta(days=1)).day
    return date(year, month, min(value.day, last_day))


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_record_bytes([value])).hexdigest()


def manifest_fingerprint(manifest: DataManifest) -> str:
    return _fingerprint(manifest)


@dataclass(frozen=True, slots=True)
class SealedHoldout:
    start: date
    end: date
    sealed_at: datetime
    data_manifest_sha256: str
    seal_sha256: str

    def __post_init__(self) -> None:
        require_aware(self.sealed_at, "holdout sealed_at")
        if self.end <= self.start:
            raise ResearchDataError("holdout end must follow start")

    def verify(self) -> bool:
        expected = hashlib.sha256(
            canonical_record_bytes(
                [
                    {
                        "kind": "sealed-holdout-v1",
                        "start": self.start,
                        "end": self.end,
                        "sealed_at": self.sealed_at,
                        "data_manifest_sha256": self.data_manifest_sha256,
                    }
                ]
            )
        ).hexdigest()
        return expected == self.seal_sha256


def seal_holdout(
    start: date,
    end: date,
    sealed_at: datetime,
    manifest: DataManifest,
) -> SealedHoldout:
    fingerprint = manifest_fingerprint(manifest)
    payload = {
        "kind": "sealed-holdout-v1",
        "start": start,
        "end": end,
        "sealed_at": sealed_at,
        "data_manifest_sha256": fingerprint,
    }
    seal = hashlib.sha256(canonical_record_bytes([payload])).hexdigest()
    return SealedHoldout(
        start=start,
        end=end,
        sealed_at=sealed_at,
        data_manifest_sha256=fingerprint,
        seal_sha256=seal,
    )


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    fold_id: str
    train_start: date
    train_end: date
    validation_start: date
    validation_end: date
    test_start: date
    test_end: date
    purge_days: int
    embargo_days: int
    holdout_seal_sha256: str

    def __post_init__(self) -> None:
        if not (
            self.train_start
            < self.train_end
            <= self.validation_start
            < self.validation_end
            <= self.test_start
            < self.test_end
        ):
            raise ResearchDataError("fold windows must be chronological and non-overlapping")
        if (self.validation_start - self.train_end).days < self.purge_days:
            raise ResearchDataError("train/validation purge gap is too short")
        if (self.test_start - self.validation_end).days < self.embargo_days:
            raise ResearchDataError("validation/test embargo gap is too short")


def generate_walk_forward_folds(
    development_start: date,
    development_end: date,
    holdout: SealedHoldout,
    *,
    purge_days: int = 1,
    embargo_days: int = 1,
) -> tuple[WalkForwardFold, ...]:
    """Generate rolling 12mo/3mo/3mo folds over development data only.

    Intervals are half-open ``[start, end)``.  The purge and embargo are calendar
    day gaps; the sealed holdout is never used as train, validation, or test.
    """
    if purge_days < 0 or embargo_days < 0:
        raise ResearchDataError("purge and embargo cannot be negative")
    if development_end <= development_start:
        raise ResearchDataError("development end must follow start")
    if development_end > holdout.start:
        raise ResearchDataError("development windows cannot touch the sealed holdout")
    if not holdout.verify():
        raise ResearchDataError("holdout seal metadata is invalid")

    folds = []
    anchor = development_start
    index = 0
    while True:
        train_end = add_months(anchor, TRAIN_MONTHS)
        validation_start = train_end + timedelta(days=purge_days)
        validation_end = add_months(validation_start, VALIDATION_MONTHS)
        test_start = validation_end + timedelta(days=embargo_days)
        test_end = add_months(test_start, TEST_MONTHS)
        if test_end > development_end:
            break
        fold = WalkForwardFold(
            fold_id=f"WF{index:03d}",
            train_start=anchor,
            train_end=train_end,
            validation_start=validation_start,
            validation_end=validation_end,
            test_start=test_start,
            test_end=test_end,
            purge_days=purge_days,
            embargo_days=embargo_days,
            holdout_seal_sha256=holdout.seal_sha256,
        )
        folds.append(fold)
        index += 1
        anchor = add_months(anchor, ROLL_MONTHS)
    return tuple(folds)


@dataclass(frozen=True, slots=True)
class ExperimentLineage:
    experiment_id: str
    parent_experiment_id: str | None
    strategy_name: str
    strategy_version: str
    created_at: datetime
    code_revision: str
    data_manifest_sha256: str
    config_sha256: str
    folds_sha256: str
    holdout_seal_sha256: str

    def __post_init__(self) -> None:
        require_aware(self.created_at, "lineage created_at")
        if not self.experiment_id or not self.strategy_name or not self.code_revision:
            raise ResearchDataError("experiment id, strategy name, and code revision are required")


def create_experiment_lineage(
    *,
    strategy_name: str,
    strategy_version: str,
    created_at: datetime,
    code_revision: str,
    manifest: DataManifest,
    config: Mapping[str, Any],
    folds: tuple[WalkForwardFold, ...],
    holdout: SealedHoldout,
    parent_experiment_id: str | None = None,
) -> ExperimentLineage:
    require_aware(created_at, "lineage created_at")
    if not holdout.verify() or any(fold.test_end > holdout.start for fold in folds):
        raise ResearchDataError("lineage cannot reference an unsealed or contaminated holdout")
    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    folds_sha = _fingerprint(folds)
    payload = {
        "kind": "research-experiment-lineage-v1",
        "parent_experiment_id": parent_experiment_id,
        "strategy_name": strategy_name,
        "strategy_version": strategy_version,
        "created_at": created_at,
        "code_revision": code_revision,
        "data_manifest_sha256": manifest_fingerprint(manifest),
        "config_sha256": config_sha,
        "folds_sha256": folds_sha,
        "holdout_seal_sha256": holdout.seal_sha256,
    }
    experiment_id = hashlib.sha256(canonical_record_bytes([payload])).hexdigest()
    return ExperimentLineage(
        experiment_id=experiment_id,
        parent_experiment_id=parent_experiment_id,
        strategy_name=strategy_name,
        strategy_version=strategy_version,
        created_at=created_at,
        code_revision=code_revision,
        data_manifest_sha256=manifest_fingerprint(manifest),
        config_sha256=config_sha,
        folds_sha256=folds_sha,
        holdout_seal_sha256=holdout.seal_sha256,
    )


__all__ = [
    "ExperimentLineage",
    "SealedHoldout",
    "WalkForwardFold",
    "add_months",
    "create_experiment_lineage",
    "generate_walk_forward_folds",
    "manifest_fingerprint",
    "seal_holdout",
]
