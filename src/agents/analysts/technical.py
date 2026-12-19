from collections.abc import Mapping
from typing import Any

from src.agents.analysts.common import bar_metrics, report
from src.models.schemas import AnalystReport, Bar


class TechnicalAnalyst:
    """Price structure plus classic indicators: ADX, BB, stoch, MFI, fib, RSI divergence."""

    role = "technical"

    def analyze(
        self,
        symbol: str,
        bars: list[Bar],
        setup: dict,
        tape: Mapping[str, Any] | None = None,
    ) -> AnalystReport:
        m = bar_metrics(bars, tape=tape)
        scores = setup.get("scores") or {}
        direction = setup.get("direction", "LONG")
        levels = setup.get("levels") or {}
        if not m:
            return report(self.role, "neutral", 0.3, f"{symbol}: insufficient bars.", ["Need more price history"])

        last, ma20, ma50, rsi, roc = m["last"], m["ma20"], m["ma50"], m["rsi"], m["roc"]
        points = []
        bull = 0
        bear = 0

        structure = m.get("structure") or "range"
        if structure == "uptrend":
            bull += 2
            points.append(
                f"Market structure uptrend: higher high ${m['swing_high']:.2f} / higher low ${m['swing_low']:.2f}"
            )
        elif structure == "downtrend":
            bear += 2
            points.append(
                f"Market structure downtrend: lower high ${m['swing_high']:.2f} / lower low ${m['swing_low']:.2f}"
            )
        else:
            bear += 1
            points.append(
                f"Range: last swing high ${m['swing_high']:.2f}, swing low ${m['swing_low']:.2f} — no HH/HL"
            )

        ema9, ema21 = m.get("ema9"), m.get("ema21")
        if ma20:
            side = "above" if last > ma20 else "below"
            if last > ma20:
                bull += 1
            else:
                bear += 1
            stack = f"Last ${last:.2f} is {abs(m['dist_ma20_pct']):.1f}% {side} MA20 ${ma20:.2f}"
            if ema9 and ema21:
                if ema9 > ema21:
                    bull += 1
                    stack += f"; EMA9 ${ema9:.2f} > EMA21 ${ema21:.2f}"
                else:
                    bear += 1
                    stack += f"; EMA9 ${ema9:.2f} < EMA21 ${ema21:.2f}"
            if ma20 and ma50:
                stack += (
                    f"; MA20 stacked {'above' if ma20 > ma50 else 'below'} MA50 ${ma50:.2f}"
                )
                if ma20 > ma50:
                    bull += 1
                else:
                    bear += 1
            points.append(stack)

        adx_val = float(m.get("adx") or 0)
        plus_di = float(m.get("plus_di") or 0)
        minus_di = float(m.get("minus_di") or 0)
        if m.get("adx_ready"):
            if adx_val >= 25 and plus_di > minus_di:
                bull += 2
                points.append(f"ADX {adx_val:.0f} with +DI {plus_di:.0f} > -DI {minus_di:.0f} — trend has strength")
            elif adx_val >= 25 and minus_di > plus_di:
                bear += 2
                points.append(f"ADX {adx_val:.0f} with -DI {minus_di:.0f} > +DI {plus_di:.0f} — downtrend has strength")
            elif adx_val < 18:
                bear += 1
                points.append(f"ADX {adx_val:.0f} — trend is weak; +DI {plus_di:.0f} / -DI {minus_di:.0f}")
            else:
                points.append(f"ADX {adx_val:.0f} developing; +DI {plus_di:.0f} / -DI {minus_di:.0f}")

        if m.get("chopping"):
            bear += 2
            points.append(f"Chop filter: efficiency {m['er']:.2f} — tape is oscillating, not trending")
        else:
            points.append(f"Trend quality: efficiency {m['er']:.2f} (higher = cleaner trend)")

        if m.get("chasing"):
            bear += 2
            vw = m.get("vwap") or last
            points.append(
                f"Chase warning: {m['ext_ma_atr']:+.1f} ATR from MA20, "
                f"{m['ext_vwap_atr']:+.1f} ATR from VWAP ${vw:.2f} — wait for a pullback"
            )
        elif m.get("pullback_long") and direction != "SHORT":
            bull += 2
            loc = "Pullback to MA/VWAP — mature long location, not a chase"
            if m.get("fib_value"):
                loc += f"; Fibonacci {m.get('fib_zone')} (${m.get('fib_50') or last:.2f} 50%)"
                bull += 1
            points.append(loc)
        elif m.get("pullback_short") and direction == "SHORT":
            bull += 1
            points.append("Pullback into MA/VWAP — short location is not extended")
        elif m.get("vwap"):
            points.append(f"VWAP ${m['vwap']:.2f}; price is {m['ext_vwap_atr']:+.1f} ATR from value")

        pct_b = float(m.get("pct_b") or 0.5)
        if m.get("bb_upper") and m.get("bb_lower"):
            if m.get("bb_squeeze"):
                bear += 1
                points.append(
                    f"Bollinger squeeze: width {m['bb_width']:.2%}, %B {pct_b:.2f} "
                    f"(bands ${m['bb_lower']:.2f}–${m['bb_upper']:.2f}) — wait for expansion"
                )
            elif pct_b >= 1.0:
                bear += 1
                points.append(f"Bollinger %B {pct_b:.2f} — close is outside the upper band (extension)")
            elif pct_b <= 0.0:
                points.append(f"Bollinger %B {pct_b:.2f} — close is outside the lower band")
            else:
                points.append(
                    f"Bollinger %B {pct_b:.2f} inside ${m['bb_lower']:.2f}–${m['bb_upper']:.2f}; "
                    f"Donchian {float(m.get('donchian_pos') or 0):.0%} of 20-bar range"
                )

        candle = m.get("candle") or "bar"
        bias = m.get("candle_bias") or "none"
        if m.get("candle_note"):
            points.append(f"Candle: {m['candle_note']}")
        if bias == "bull":
            bull += 2 if candle in {"bullish_engulfing", "hammer"} else 1
        elif bias == "bear":
            bear += 2 if candle in {"bearish_engulfing", "shooting_star"} else 1
        elif candle in {"doji", "inside_bar"}:
            bear += 1

        stoch_k = float(m.get("stoch_k") or 50)
        stoch_d = float(m.get("stoch_d") or 50)
        mfi = float(m.get("mfi") or 50)
        cmf = float(m.get("cmf") or 0)
        mom_bits = [f"RSI {rsi:.0f}", f"Stoch {stoch_k:.0f}/{stoch_d:.0f}", f"MFI {mfi:.0f}", f"CMF {cmf:+.2f}"]
        if m.get("macd_rising") and m.get("macd", 0) > 0:
            bull += 1
            mom_bits.append("MACD hist + rising")
        elif m.get("macd", 0) < 0 and not m.get("macd_rising"):
            bear += 1
            mom_bits.append("MACD hist fading")
        if stoch_k >= 80:
            bear += 1
        elif stoch_k <= 20 and direction != "SHORT":
            bull += 1
        if mfi >= 80:
            bear += 1
        elif mfi <= 20:
            bull += 1
        if cmf <= -0.15:
            bear += 1
        elif cmf >= 0.1:
            bull += 1
        if rsi >= 70:
            bear += 1
            mom_bits.append("overbought")
        elif rsi <= 30:
            bull += 1
            mom_bits.append("oversold")
        points.append("Momentum: " + ", ".join(mom_bits))

        rsi_div = m.get("rsi_div") or "none"
        if rsi_div == "bear":
            bear += 2
            points.append("RSI bearish divergence: price made a higher high, RSI did not — momentum is fading")
        elif rsi_div == "bull":
            bull += 2
            points.append("RSI bullish divergence: price made a lower low, RSI did not — selling is exhausting")

        entry = float(levels.get("entry") or 0)
        stop = float(levels.get("stop") or 0)
        target = float(levels.get("target") or 0)
        if entry and stop and target:
            stop_pct = abs(entry - stop) / entry * 100
            tgt_pct = abs(target - entry) / entry * 100
            swing_note = ""
            if direction == "LONG" and m.get("swing_low"):
                swing_note = f"; last swing low ${m['swing_low']:.2f}"
            elif direction == "SHORT" and m.get("swing_high"):
                swing_note = f"; last swing high ${m['swing_high']:.2f}"
            points.append(
                f"{direction} plan: entry ${entry:.2f}, stop ${stop:.2f} ({stop_pct:.1f}%), "
                f"target ${target:.2f} ({tgt_pct:.1f}%){swing_note}"
            )
        points.append(
            f"20-bar range ${m['lo20']:.2f}–${m['hi20']:.2f}; "
            f"{abs(m['pct_from_high']):.1f}% off high, ROC {roc:+.1f}%"
        )

        if direction == "SHORT":
            stance = "bearish" if bear >= bull else "bullish" if bull > bear + 1 else "neutral"
        else:
            stance = "bullish" if bull > bear else "bearish" if bear > bull else "neutral"
        if direction == "LONG" and (m.get("chasing") or m.get("chopping") or structure == "downtrend"):
            stance = "bearish"
        if direction == "SHORT" and (m.get("chopping") or structure == "uptrend"):
            stance = "bullish"
        if direction == "LONG" and bias == "bear" and candle in {"bearish_engulfing", "shooting_star"}:
            stance = "bearish"
        if direction == "SHORT" and bias == "bull" and candle in {"bullish_engulfing", "hammer"}:
            stance = "bullish"
        if direction == "LONG" and rsi_div == "bear":
            stance = "bearish"
        if direction == "SHORT" and rsi_div == "bull":
            stance = "bullish"
        if direction == "LONG" and m.get("di_bear") and adx_val >= 25:
            stance = "bearish"
        if direction == "SHORT" and m.get("di_bull") and adx_val >= 25:
            stance = "bullish"

        trend = scores.get("trend", 0)
        mom = scores.get("momentum", 0)
        summary = (
            f"{symbol} technicals {stance}: {structure}, candle {candle.replace('_', ' ')}, "
            f"ADX {adx_val:.0f}, ER {m['er']:.2f}, RSI {rsi:.0f}, stoch {stoch_k:.0f}, "
            f"trend {trend:.0f}/25, mom {mom:.0f}/25."
        )
        return report(self.role, stance, 0.55 + 0.08 * min(3, abs(bull - bear)), summary, points)
