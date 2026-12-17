from time import time

from sqlalchemy import select

from src.config import settings
from src.logging_config import logger

SCORE_CAP = 80
LIVE_SCORE_FLOOR = 75
STOP_CAP = 0.03
CANNED_INSIGHTS = (
    "review entry timing",
    "continue monitoring patterns",
    "waiting for closed trades",
)


def classify_close(
    symbol: str,
    pnl: float,
    reason: str,
    entry: float = 0.0,
    stop: float = 0.0,
    target: float = 0.0,
    direction: str = "LONG",
) -> list[str]:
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
    tags = classify_close(symbol, pnl, reason, entry, stop, target, direction)
    if "fake_target" in tags:
        return (
            f"{symbol} tagged {reason} but lost {pnl:.2f}%. "
            "Do not exit a target unless the fill is actually green. Prefer a candle confirm."
        )
    if "inverted_target" in tags:
        return (
            f"{symbol} had target on the wrong side of entry "
            f"(entry {entry:.2f} vs target {target:.2f}). Rebase levels on fill."
        )
    if "spread_chop" in tags:
        return (
            f"{symbol} lost {pnl:.2f}% on {reason} — spread/noise, not a thesis fail. "
            "Widen stop past ATR and skip thin names."
        )
    if pnl < 0:
        return (
            f"Loss on {symbol} ({pnl:.2f}%, {reason}). "
            "Keep trading; next entry needs structure + candle, not a chase."
        )
    return f"Win on {symbol} ({pnl:.2f}%, {reason}). Keep the same structure/pullback filter."


def is_canned_insight(text: str) -> bool:
    lower = (text or "").strip().lower()
    if not lower or len(lower) < 24:
        return True
    return any(p in lower for p in CANNED_INSIGHTS)


class AdaptiveRules:
    """Tighten filters after losses, and remember *why* so the next tape is different."""

    def __init__(self) -> None:
        self.min_score = max(settings.top_setup_score_threshold, LIVE_SCORE_FLOOR)
        self.min_stop_pct = 0.015
        self.min_hold_seconds = 600
        self.symbol_cooldown_until: dict[str, float] = {}
        self.recent_pnls: list[float] = []
        self.halted_until = 0.0
        self.last_lesson = "Waiting for closed trades."
        self.consecutive_losses = 0
        self.patterns: dict[str, int] = {}
        self.lessons: list[str] = []
        self.require_candle = False
        self.train_report: dict = {}
        self.playbook_cache: dict = {}
        self.chart_book: dict = {}

    @property
    def halted(self) -> bool:
        return False

    def symbol_blocked(self, symbol: str) -> bool:
        return time() < self.symbol_cooldown_until.get(symbol, 0)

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
    ) -> None:
        self.recent_pnls = (self.recent_pnls + [float(pnl)])[-20:]
        self.halted_until = 0.0
        tags = classify_close(symbol, pnl, reason, entry, stop, target, direction)
        for tag in tags:
            self.patterns[tag] = int(self.patterns.get(tag, 0)) + 1
        if "require_candle" not in (self.train_report or {}):
            self.require_candle = self.patterns.get("fake_target", 0) >= 2 or self.patterns.get("inverted_target", 0) >= 1
        from src.learning.chart import lesson_from_chart, record_chart_close

        record_chart_close(self.chart_book, context, pnl)
        lesson = lesson_from_close(symbol, pnl, reason, entry, stop, target, direction)
        extras = [lesson]
        chart_lesson = lesson_from_chart(symbol, pnl, direction, context)
        if chart_lesson:
            extras.append(chart_lesson)
        self.lessons = (self.lessons + extras)[-12:]
        hist = LIVE_SCORE_FLOOR
        if pnl < 0:
            self.consecutive_losses += 1
            lifted = self.min_score + 1
            self.min_score = min(SCORE_CAP, max(lifted, hist))
            self.min_stop_pct = min(STOP_CAP, self.min_stop_pct + 0.002)
            self.min_hold_seconds = min(1800, self.min_hold_seconds + 120)
            self.symbol_cooldown_until[symbol] = time() + 4 * 3600
        else:
            self.consecutive_losses = 0
            lowered = max(settings.top_setup_score_threshold, self.min_score - 1)
            self.min_score = max(hist, lowered) if hist else lowered
        self.refresh_playbook()
        logger.info(
            "adaptive_rules_updated",
            min_score=self.min_score,
            min_stop_pct=self.min_stop_pct,
            halted=False,
            patterns=self.patterns,
            require_candle=self.require_candle,
            lesson=self.last_lesson,
            playbook=self.playbook_cache.get("rules"),
            chart=list((self.chart_book or {}).keys())[:8],
        )

    def apply_train_fit(self, report: dict) -> None:
        """Apply walk-forward Alpaca study without replaying live loss streak."""
        self.train_report = dict(report)
        self.min_score = LIVE_SCORE_FLOOR
        if "require_candle" in report:
            self.require_candle = bool(report["require_candle"])
        if report.get("min_stop_pct"):
            self.min_stop_pct = min(STOP_CAP, max(0.015, float(report["min_stop_pct"])))
        train_lesson = str(report.get("lesson") or "")
        if train_lesson and train_lesson not in self.lessons:
            self.lessons = [train_lesson] + list(self.lessons)
            self.lessons = self.lessons[-12:]
        self.refresh_playbook()
        logger.info(
            "adaptive_train_applied",
            min_score=self.min_score,
            require_candle=self.require_candle,
            trades=report.get("trades"),
            win_rate=report.get("win_rate"),
            expectancy=report.get("expectancy"),
            lesson=self.last_lesson,
        )

    def absorb_history(self, trades: list) -> None:
        """Rebuild pattern counts from closed trades without re-tightening the floor."""
        self.patterns = {}
        self.lessons = []
        for t in trades[-20:]:
            pnl = float(t.pnl_pct or 0)
            entry = float(t.entry_price or 0)
            target = float(t.target_price or 0)
            direction = t.direction or "LONG"
            if pnl < 0 and direction != "SHORT" and target and entry and target <= entry:
                reason = "target_hit"
            elif pnl < 0 and abs(pnl) < 1.0:
                reason = "target_hit"
            elif pnl < 0:
                reason = "stop_hit"
            else:
                reason = "target_hit"
            tags = classify_close(t.symbol, pnl, reason, entry, float(t.stop_loss or 0), target, direction)
            for tag in tags:
                self.patterns[tag] = int(self.patterns.get(tag, 0)) + 1
            self.lessons.append(
                lesson_from_close(t.symbol, pnl, reason, entry, float(t.stop_loss or 0), target, direction)
            )
        self.recent_pnls = [float(t.pnl_pct or 0) for t in trades[-20:]]
        train_lesson = str((self.train_report or {}).get("lesson") or "")
        if train_lesson:
            self.lessons = [train_lesson] + [x for x in self.lessons if x != train_lesson]
        self.lessons = self.lessons[-12:]
        self.require_candle = self.patterns.get("fake_target", 0) >= 2 or self.patterns.get("inverted_target", 0) >= 1
        trailing = 0
        for t in reversed(trades[-20:]):
            if float(t.pnl_pct or 0) < 0:
                trailing += 1
            else:
                break
        self.consecutive_losses = trailing
        self.min_score = min(SCORE_CAP, max(LIVE_SCORE_FLOOR, LIVE_SCORE_FLOOR + trailing))
        self.min_stop_pct = min(STOP_CAP, 0.015 + 0.002 * trailing)
        self._reapply_train()
        self.refresh_playbook()

    def rebuild_chart_book(self, rows: list[tuple[float, dict | None]]) -> None:
        """Rebuild chart stats from (pnl, context) without touching the score floor."""
        from src.learning.chart import record_chart_close

        self.chart_book = {}
        for pnl, ctx in rows:
            if ctx:
                record_chart_close(self.chart_book, ctx, float(pnl))
        self.refresh_playbook()

    def _reapply_train(self) -> None:
        report = self.train_report or {}
        if int(report.get("trades") or 0) < 20:
            return
        if "require_candle" in report:
            self.require_candle = bool(report["require_candle"])
        # Live filter stays at 75 even if the 365d study preferred 80.
        self.min_score = min(SCORE_CAP, max(LIVE_SCORE_FLOOR, LIVE_SCORE_FLOOR + int(self.consecutive_losses or 0)))
        if report.get("lesson") and report["lesson"] not in self.lessons:
            self.lessons = [str(report["lesson"])] + list(self.lessons)
            self.lessons = self.lessons[-12:]

    def refresh_playbook(self) -> dict:
        from src.learning.playbook import build_playbook

        pb = build_playbook(self)
        self.playbook_cache = pb
        self.last_lesson = pb["summary"]
        return pb

    def snapshot(self) -> dict:
        pb = self.refresh_playbook()
        return {
            "min_score": self.min_score,
            "min_stop_pct": round(self.min_stop_pct * 100, 2),
            "min_hold_seconds": self.min_hold_seconds,
            "halted": self.halted,
            "consecutive_losses": self.consecutive_losses,
            "last_lesson": pb["summary"],
            "require_candle": self.require_candle,
            "patterns": dict(self.patterns),
            "lessons": list(self.lessons[-8:]),
            "train": dict(self.train_report) if getattr(self, "train_report", None) else {},
            "playbook_rules": list(pb.get("rules") or []),
            "playbook_supports": list(pb.get("supports") or []),
            "playbook_objections": list(pb.get("objections") or []),
            "chart_book": dict(self.chart_book),
        }

    def to_payload(self) -> dict:
        return {
            "min_score": self.min_score,
            "min_stop_pct": self.min_stop_pct,
            "min_hold_seconds": self.min_hold_seconds,
            "symbol_cooldown_until": dict(self.symbol_cooldown_until),
            "recent_pnls": list(self.recent_pnls),
            "halted_until": self.halted_until,
            "last_lesson": self.last_lesson,
            "consecutive_losses": self.consecutive_losses,
            "patterns": dict(self.patterns),
            "lessons": list(self.lessons),
            "require_candle": self.require_candle,
            "train_report": dict(self.train_report),
            "chart_book": dict(self.chart_book),
        }

    def load_payload(self, data: dict) -> None:
        if not data:
            return
        self.min_score = min(SCORE_CAP, int(data.get("min_score") or self.min_score))
        self.min_stop_pct = min(STOP_CAP, float(data.get("min_stop_pct") or self.min_stop_pct))
        self.min_hold_seconds = int(data.get("min_hold_seconds") or self.min_hold_seconds)
        raw_cd = data.get("symbol_cooldown_until") or {}
        self.symbol_cooldown_until = {str(k): float(v) for k, v in raw_cd.items()}
        self.recent_pnls = [float(x) for x in (data.get("recent_pnls") or [])][-20:]
        self.halted_until = 0.0
        self.last_lesson = str(data.get("last_lesson") or self.last_lesson)
        if "Halt" in self.last_lesson or is_canned_insight(self.last_lesson):
            self.last_lesson = (
                f"Still trading after losses. Score≥{self.min_score}, "
                f"stop≥{self.min_stop_pct:.1%}. Loser tickers cooled 4h."
            )
        self.consecutive_losses = int(data.get("consecutive_losses") or 0)
        raw_pat = data.get("patterns") or {}
        self.patterns = {str(k): int(v) for k, v in raw_pat.items()}
        self.lessons = [str(x) for x in (data.get("lessons") or [])][-12:]
        self.require_candle = bool(data.get("require_candle") or self.patterns.get("fake_target", 0) >= 2)
        self.train_report = dict(data.get("train_report") or {})
        raw_chart = data.get("chart_book") or {}
        self.chart_book = {str(k): dict(v) for k, v in raw_chart.items() if isinstance(v, dict)}
        self._reapply_train()
        self.refresh_playbook()


rules = AdaptiveRules()


async def persist_rules() -> None:
    from datetime import datetime

    from src.models.db import AdaptiveState, async_session

    async with async_session() as session:
        row = (await session.execute(select(AdaptiveState).limit(1))).scalar_one_or_none()
        if not row:
            row = AdaptiveState(id=1, payload={})
            session.add(row)
        row.payload = rules.to_payload()
        row.updated_at = datetime.utcnow()
        await session.commit()


async def restore_rules() -> None:
    from src.models.db import AdaptiveState, TradeRecord, async_session

    async with async_session() as session:
        row = (await session.execute(select(AdaptiveState).limit(1))).scalar_one_or_none()
        if row and row.payload:
            rules.load_payload(row.payload)
            closed = (
                await session.execute(
                    select(TradeRecord)
                    .where(TradeRecord.status == "closed")
                    .order_by(TradeRecord.closed_at.asc())
                )
            ).scalars().all()
            if closed:
                rules.absorb_history(list(closed))
            logger.info(
                "adaptive_rules_restored",
                min_score=rules.min_score,
                consecutive_losses=rules.consecutive_losses,
                halted=rules.halted,
                require_candle=rules.require_candle,
                patterns=rules.patterns,
                lesson=rules.last_lesson,
                playbook=(rules.playbook_cache or {}).get("rules"),
            )
            return
        closed = (
            await session.execute(
                select(TradeRecord)
                .where(TradeRecord.status == "closed")
                .order_by(TradeRecord.closed_at.asc())
            )
        ).scalars().all()
    if not closed:
        return
    for t in closed[-20:]:
        rules.record_outcome(t.symbol, float(t.pnl_pct or 0), "replay")
    await persist_rules()
    logger.info(
        "adaptive_rules_replayed",
        trades=min(20, len(closed)),
        min_score=rules.min_score,
        consecutive_losses=rules.consecutive_losses,
        halted=rules.halted,
        lesson=rules.last_lesson,
    )
