from collections.abc import Mapping
from typing import Any

from src.agents.analysts.common import bar_metrics, report
from src.models.schemas import AnalystReport, Bar


class QuantAnalyst:
    """Statistical tape: relative volume, realized vol, expectancy geometry."""

    role = "quant"

    def analyze(
        self,
        symbol: str,
        bars: list[Bar],
        setup: dict,
        tape: Mapping[str, Any] | None = None,
    ) -> AnalystReport:
        m = bar_metrics(bars, tape=tape)
        levels = setup.get("levels") or {}
        scores = setup.get("scores") or {}
        if not m:
            return report(self.role, "neutral", 0.3, f"{symbol}: no quant window.", ["Empty bar set"])

        entry = float(levels.get("entry") or m["last"])
        stop = float(levels.get("stop") or 0)
        target = float(levels.get("target") or 0)
        risk = abs(entry - stop)
        reward = abs(target - entry)
        rr = reward / risk if risk else 0.0
        rel_vol = m["rel_vol"]
        atr_pct = m["atr_pct"]
        bar_vol = m["bar_vol"]
        # Preserve the legacy stance input without calling it annualized: this
        # tape does not carry a timeframe from which annualization could be derived.
        legacy_vol_scale = m["ann_vol"]
        stop_pct = (risk / entry * 100) if entry else 0.0
        noise_ok = stop_pct >= atr_pct * 0.9 if atr_pct else True

        adx_val = float(m.get("adx") or 0)
        mfi = float(m.get("mfi") or 50)
        cmf = float(m.get("cmf") or 0)
        pct_b = float(m.get("pct_b") or 0.5)
        points = [
            f"R:R {rr:.2f} — risk ${risk:.2f} vs reward ${reward:.2f} per share",
            f"Stop is {stop_pct:.2f}% from entry vs ATR {atr_pct:.2f}% "
            + ("(covers typical noise)" if noise_ok else "(inside ATR — likely noise-stopped)"),
            f"Relative volume {rel_vol:.2f}x 20-bar average "
            + ("— participation is real" if rel_vol >= 1.2 else "— tape is quiet"),
            f"Money flow: MFI {mfi:.0f}, CMF {cmf:+.2f}, OBV 20-bar {float(m.get('obv_change') or 0):+.2f}",
            f"Vol regime: ADX {adx_val:.0f}, Bollinger %B {pct_b:.2f}"
            + (", squeeze — expansion not confirmed" if m.get("bb_squeeze") else ""),
            f"Realized RMS vol ~{bar_vol:.2f}% per bar from last {min(m['bars'], 20)} returns; not annualized",
            f"Volume factor {float(scores.get('volume') or 0):.0f}/25, risk factor {float(scores.get('risk') or 0):.0f}/10",
        ]
        if not noise_ok:
            points.append("Quant objection: stop sits inside one ATR; widen or skip")
        if rr < 1.2:
            points.append("Quant objection: gross payoff under 1.2R before costs and slippage")
        if rel_vol < 0.8:
            points.append("Quant objection: no volume confirmation of the move")
        if m.get("bb_squeeze"):
            points.append("Quant objection: bands are compressed; breakout quality is unproven")
        if cmf <= -0.15:
            points.append("Quant objection: Chaikin money flow is distributing")

        bull = int(rr >= 1.5) + int(rel_vol >= 1.2) + int(noise_ok) + int(cmf >= 0.05)
        bear = (
            int(rr < 1.2)
            + int(legacy_vol_scale > 80)
            + int(not noise_ok)
            + int(bool(m.get("bb_squeeze")))
            + int(cmf <= -0.15)
        )
        if bull > bear:
            stance = "bullish"
        elif bear > bull:
            stance = "bearish"
        else:
            stance = "neutral"
        summary = (
            f"{symbol} quant: R:R {rr:.2f}, stop {stop_pct:.2f}% vs ATR {atr_pct:.2f}%, "
            f"rel vol {rel_vol:.2f}x, MFI {mfi:.0f}, ADX {adx_val:.0f}, "
            f"bar RMS vol {bar_vol:.2f}% — {stance}."
        )
        return report(self.role, stance, 0.62, summary, points)
