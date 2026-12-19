"""Persistent trade history supplied to Kimi as non-binding evidence.

This module deliberately contains no live score floors, symbol cooldowns, candle
requirements, stop multipliers, hold-time changes, or allocation adjustments.
"""

from src.logging_config import logger

CANNED_INSIGHTS = (
    "review entry timing",
    "continue monitoring patterns",
    "waiting for closed trades",
)
OPERATIONAL_CLOSE_REASONS = frozenset({"protection_failed"})


def classify_close(
    symbol: str,
    pnl: float,
    reason: str,
    entry: float = 0.0,
    stop: float = 0.0,
    target: float = 0.0,
    direction: str = "LONG",
) -> list[str]:
    """Tag observable close anomalies without turning them into trading rules."""
    tags: list[str] = []
    if pnl < 0 and reason == "target_hit":
        tags.append("fake_target")
    if pnl < 0 and abs(pnl) < 1.0:
        tags.append("spread_chop")
    if direction == "LONG" and entry and target and target <= entry:
        tags.append("inverted_target")
    if direction == "SHORT" and entry and target and target >= entry:
        tags.append("inverted_target")
    return tags


def lesson_from_close(
    symbol: str,
    pnl: float,
    reason: str,
    entry: float = 0.0,
    stop: float = 0.0,
    target: float = 0.0,
    direction: str = "LONG",
) -> str:
    """Factual fallback observation used only when Kimi is unavailable or invalid."""
    if reason in OPERATIONAL_CLOSE_REASONS:
        return (
            f"{symbol} recorded {pnl:.2f}% on {reason}; this is execution-protection "
            "evidence, not a strategy setup win or loss. Review broker stop-leg "
            "visibility and the fail-closed cleanup."
        )
    tags = classify_close(symbol, pnl, reason, entry, stop, target, direction)
    if "fake_target" in tags:
        return (
            f"{symbol} recorded {reason} with {pnl:.2f}% PnL; the close-reason/fill "
            "classification is inconsistent and should be reviewed as data quality evidence."
        )
    if "inverted_target" in tags:
        return (
            f"{symbol} had an inverted target at entry {entry:.2f} versus target {target:.2f}; "
            "this is recorded as a level-geometry anomaly."
        )
    if "spread_chop" in tags:
        return (
            f"{symbol} closed at {pnl:.2f}% on {reason}; the small loss is retained as "
            "spread/noise evidence, not proof that the setup thesis failed."
        )
    outcome = "gain" if pnl >= 0 else "loss"
    detail = f" Plan levels were entry {entry:.2f}, stop {stop:.2f}, target {target:.2f}." if entry else ""
    return f"{symbol} {direction} recorded a {pnl:.2f}% {outcome} on {reason}.{detail}"


def is_canned_insight(text: str) -> bool:
    lower = (text or "").strip().lower()
    if not lower or len(lower) < 24:
        return True
    return any(p in lower for p in CANNED_INSIGHTS)


class AdaptiveRules:
    """Backward-compatible name for the evidence store; nothing here authorizes trades."""

    def __init__(self) -> None:
        self.recent_pnls: list[float] = []
        self.last_lesson = "Waiting for closed trades."
        self.consecutive_losses = 0
        self.patterns: dict[str, int] = {}
        self.lessons: list[str] = []
        self.train_report: dict = {}
        self.playbook_cache: dict = {}
        self.chart_book: dict = {}
        # Close lessons are keyed by durable trade identity during canonical
        # rebuilds. snapshot_version is managed only by the locked SQL protocol.
        self.lesson_by_trace: dict[str, str] = {}
        self.snapshot_version = 0
        self._snapshot_loaded = False

    def record_outcome(
        self,
        symbol: str,
        pnl: float,
        reason: str,
        entry: float = 0.0,
        stop: float = 0.0,
        target: float = 0.0,
        direction: str = "LONG",
        context: dict | None = None,
        insight: str | None = None,
    ) -> None:
        if reason in OPERATIONAL_CLOSE_REASONS:
            candidate = str(insight or "").strip()
            lesson = candidate if not is_canned_insight(candidate) else lesson_from_close(
                symbol, pnl, reason, entry, stop, target, direction
            )
            self.lessons = (self.lessons + [lesson])[-12:]
            self.refresh_playbook()
            logger.info(
                "operational_trade_evidence_recorded",
                symbol=symbol,
                reason=reason,
                lesson=lesson,
            )
            return
        self.recent_pnls = (self.recent_pnls + [float(pnl)])[-20:]
        tags = classify_close(symbol, pnl, reason, entry, stop, target, direction)
        for tag in tags:
            self.patterns[tag] = int(self.patterns.get(tag, 0)) + 1

        from src.learning.chart import lesson_from_chart, record_chart_close

        record_chart_close(self.chart_book, context, pnl)
        candidate = str(insight or "").strip()
        lesson = candidate if not is_canned_insight(candidate) else lesson_from_close(
            symbol, pnl, reason, entry, stop, target, direction
        )
        observations = [lesson]
        chart_lesson = lesson_from_chart(symbol, pnl, direction, context)
        if chart_lesson:
            observations.append(chart_lesson)
        self.lessons = (self.lessons + observations)[-12:]
        self.consecutive_losses = self.consecutive_losses + 1 if pnl < 0 else 0
        self.refresh_playbook()
        logger.info(
            "trade_evidence_recorded",
            symbol=symbol,
            consecutive_losses=self.consecutive_losses,
            patterns=self.patterns,
            lesson=self.last_lesson,
        )

    def rebuild_receipted_history(self, entries: list[dict], train_report: dict | None = None) -> None:
        """Canonicalize close evidence from receipted durable facts, never old aggregates.

        Each lesson is replaced by trace_id rather than matched to earlier text, so
        accounting corrections update the same observation without duplication.
        """
        self.recent_pnls = []
        self.consecutive_losses = 0
        self.patterns = {}
        self.chart_book = {}
        self.lesson_by_trace = {}
        self.train_report = dict(train_report or {})

        from src.learning.chart import record_chart_close

        strategy_pnls: list[float] = []
        trailing = 0
        for entry in entries:
            pnl = float(entry.get("pnl_pct") or 0)
            reason = str(entry.get("reason") or "unknown")
            operational = reason in OPERATIONAL_CLOSE_REASONS
            if not operational:
                strategy_pnls.append(pnl)
                trailing = trailing + 1 if pnl < 0 else 0
            trace_id = str(entry["trace_id"])
            insight = str(entry.get("insight") or "").strip()
            if is_canned_insight(insight):
                insight = lesson_from_close(
                    str(entry.get("symbol") or ""),
                    pnl,
                    reason,
                    float(entry.get("entry") or 0),
                    float(entry.get("stop") or 0),
                    float(entry.get("target") or 0),
                    str(entry.get("direction") or "LONG"),
                )
            self.lesson_by_trace[trace_id] = insight
            context = entry.get("context")
            if not operational and context:
                record_chart_close(self.chart_book, context, pnl)

        recent_entries = entries[-20:]
        for entry in recent_entries:
            reason = str(entry.get("reason") or "unknown")
            if reason in OPERATIONAL_CLOSE_REASONS:
                continue
            tags = classify_close(
                str(entry.get("symbol") or ""),
                float(entry.get("pnl_pct") or 0),
                reason,
                float(entry.get("entry") or 0),
                float(entry.get("stop") or 0),
                float(entry.get("target") or 0),
                str(entry.get("direction") or "LONG"),
            )
            for tag in tags:
                self.patterns[tag] = int(self.patterns.get(tag, 0)) + 1

        self.recent_pnls = strategy_pnls[-20:]
        self.consecutive_losses = trailing
        recent_ids = [str(entry["trace_id"]) for entry in recent_entries]
        self.lessons = [self.lesson_by_trace[trace_id] for trace_id in recent_ids][-12:]
        train_lesson = str((self.train_report or {}).get("lesson") or "")
        if train_lesson:
            self.lessons = ([train_lesson] + self.lessons)[-12:]
        self.refresh_playbook()

    def apply_train_fit(self, report: dict) -> None:
        """Retain the legacy in-sample study as non-binding evidence, never as parameters."""
        self.train_report = dict(report)
        train_lesson = str(report.get("lesson") or "")
        if train_lesson and train_lesson not in self.lessons:
            self.lessons = ([train_lesson] + list(self.lessons))[-12:]
        self.refresh_playbook()
        logger.info(
            "training_evidence_recorded",
            trades=report.get("trades"),
            win_rate=report.get("win_rate"),
            expectancy=report.get("expectancy"),
        )

    def absorb_history(self, trades: list) -> None:
        """Rebuild aggregate evidence while preserving existing Kimi journal observations."""
        self.patterns = {}
        rebuilt_lessons: list[str] = []
        lesson_replacements: dict[str, str] = {}
        strategy_trades = []
        for t in trades[-20:]:
            pnl = float(t.pnl_pct or 0)
            entry = float(t.entry_price or 0)
            target = float(t.target_price or 0)
            direction = t.direction or "LONG"
            recorded_reason = str(getattr(t, "close_reason", "") or "").strip()
            if pnl < 0 and direction != "SHORT" and target and entry and target <= entry:
                legacy_reason = "target_hit"
            elif pnl < 0 and abs(pnl) < 1.0:
                legacy_reason = "target_hit"
            elif pnl < 0:
                legacy_reason = "stop_hit"
            else:
                legacy_reason = "target_hit"
            reason = recorded_reason or legacy_reason
            if reason not in OPERATIONAL_CLOSE_REASONS:
                strategy_trades.append(t)
                tags = classify_close(
                    t.symbol, pnl, reason, entry, float(t.stop_loss or 0), target, direction
                )
                for tag in tags:
                    self.patterns[tag] = int(self.patterns.get(tag, 0)) + 1
            lesson = lesson_from_close(
                t.symbol, pnl, reason, entry, float(t.stop_loss or 0), target, direction
            )
            rebuilt_lessons.append(lesson)
            for previous_reason in {legacy_reason, "replay", "broker_exit"}:
                previous = lesson_from_close(
                    t.symbol,
                    pnl,
                    previous_reason,
                    entry,
                    float(t.stop_loss or 0),
                    target,
                    direction,
                )
                if previous != lesson:
                    lesson_replacements[previous] = lesson
            # The oldest first-start replay recorded no plan levels at all.
            planless_replay = lesson_from_close(t.symbol, pnl, "replay")
            if planless_replay != lesson:
                lesson_replacements[planless_replay] = lesson
        self.recent_pnls = [float(t.pnl_pct or 0) for t in strategy_trades[-20:]]
        train_lesson = str((self.train_report or {}).get("lesson") or "")
        existing = [
            lesson_replacements.get(x, x) for x in self.lessons if x and x != train_lesson
        ]
        self.lessons = (existing or rebuilt_lessons)[-12:]
        if train_lesson:
            self.lessons = ([train_lesson] + self.lessons)[-12:]
        trailing = 0
        for t in reversed(strategy_trades[-20:]):
            if float(t.pnl_pct or 0) < 0:
                trailing += 1
            else:
                break
        self.consecutive_losses = trailing
        self.refresh_playbook()

    def rebuild_chart_book(self, rows: list[tuple[float, dict | None]]) -> None:
        from src.learning.chart import record_chart_close

        self.chart_book = {}
        for pnl, ctx in rows:
            if ctx:
                record_chart_close(self.chart_book, ctx, float(pnl))
        self.refresh_playbook()

    def refresh_playbook(self) -> dict:
        from src.learning.playbook import build_playbook

        pb = build_playbook(self)
        self.playbook_cache = pb
        self.last_lesson = pb["summary"]
        return pb

    def snapshot(self) -> dict:
        pb = self.refresh_playbook()
        pnls = self.recent_pnls
        wins = len([p for p in pnls if p > 0])
        return {
            "evidence_only": True,
            "recent_trades": len(pnls),
            "recent_win_rate": round(wins / len(pnls) * 100, 2) if pnls else 0.0,
            "recent_avg_pnl_pct": round(sum(pnls) / len(pnls), 3) if pnls else 0.0,
            "consecutive_losses": self.consecutive_losses,
            "last_lesson": pb["summary"],
            "patterns": dict(self.patterns),
            "lessons": list(self.lessons[-8:]),
            "train": dict(self.train_report),
            "playbook_observations": list(pb.get("observations") or []),
            "playbook_supports": list(pb.get("supports") or []),
            "playbook_objections": list(pb.get("objections") or []),
            "chart_book": dict(self.chart_book),
        }

    def to_payload(self) -> dict:
        return {
            "schema_version": 3,
            "recent_pnls": list(self.recent_pnls),
            "last_lesson": self.last_lesson,
            "consecutive_losses": self.consecutive_losses,
            "patterns": dict(self.patterns),
            "lessons": list(self.lessons),
            "train_report": dict(self.train_report),
            "chart_book": dict(self.chart_book),
            "lesson_by_trace": dict(self.lesson_by_trace),
        }

    def load_payload(self, data: dict) -> None:
        if not data:
            return
        # Legacy gate fields are intentionally ignored during migration.
        self.recent_pnls = [float(x) for x in (data.get("recent_pnls") or [])][-20:]
        self.last_lesson = str(data.get("last_lesson") or self.last_lesson)
        self.consecutive_losses = int(data.get("consecutive_losses") or 0)
        raw_pat = data.get("patterns") or {}
        self.patterns = {str(k): int(v) for k, v in raw_pat.items()}
        self.lessons = [str(x) for x in (data.get("lessons") or [])][-12:]
        self.train_report = dict(data.get("train_report") or {})
        raw_chart = data.get("chart_book") or {}
        self.chart_book = {str(k): dict(v) for k, v in raw_chart.items() if isinstance(v, dict)}
        raw_lessons = data.get("lesson_by_trace") or {}
        self.lesson_by_trace = {
            str(k): str(v) for k, v in raw_lessons.items() if isinstance(k, str)
        }
        self.refresh_playbook()


rules = AdaptiveRules()


async def persist_rules(*, train_report: dict | None = None) -> None:
    """Serialize training evidence without replacing newer canonical close facts."""
    from src.agents.learn import LearnAgent

    await LearnAgent(None).persist_training(train_report or rules.train_report)


async def restore_rules(*, persist_replay: bool = True) -> None:
    """Use the same receipt-aware recovery path as live closes and catch-up."""
    from src.agents.learn import LearnAgent

    await LearnAgent(None).restore(persist_replay=persist_replay)
    logger.info(
        "trade_evidence_restored",
        consecutive_losses=rules.consecutive_losses,
        patterns=rules.patterns,
        lesson=rules.last_lesson,
    )
