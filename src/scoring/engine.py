from collections.abc import Mapping
from typing import Any

from src.config import settings
from src.models.schemas import Bar, FactorScores, SetupLevels, TradeDirection, TradeSetup
from src.scoring.tape import read_tape, rsi, sma


def _sma(values: list[float], window: int) -> float | None:
    return sma(values, window)


def _rsi(closes: list[float], period: int = 14) -> float:
    return rsi(closes, period)


class ScoringEngine:
    """Deterministic 5-factor scoring with structure-aware levels."""

    MAX_TREND = 25.0
    MAX_MOMENTUM = 25.0
    MAX_VOLUME = 25.0
    MAX_CATALYST = 15.0
    MAX_RISK = 10.0

    def score(
        self,
        symbol: str,
        bars: list[Bar],
        sector: str | None = None,
        tape: Mapping[str, Any] | None = None,
    ) -> TradeSetup:
        # Optional derived evidence preserves the legacy API while allowing all
        # desks to share the exact same immutable newest-100 tape snapshot.
        tape = read_tape(bars) if tape is None else tape
        if not tape or tape.get("bars", 0) < 20:
            return self._default_setup(symbol, bars)

        last = tape["last"]
        ma20, ma50 = tape["ma20"], tape["ma50"]
        structure = tape["structure"]
        chopping = tape["chopping"]
        chasing = tape["chasing"]

        ema9, ema21 = tape.get("ema9"), tape.get("ema21")
        adx_val = float(tape.get("adx") or 0)
        long_ok = structure == "uptrend" and not chopping and not (
            chasing and not tape["pullback_long"]
        )
        short_ok = structure == "downtrend" and not chopping and not (
            chasing and not tape["pullback_short"]
        )
        directional = long_ok or short_ok
        if structure == "downtrend" or (structure == "range" and ma20 and last < ma20):
            direction = TradeDirection.SHORT
        else:
            direction = TradeDirection.LONG

        trend_score = 12.0
        if chopping:
            trend_score = 8.0
        elif structure == "uptrend" and ma20 and last > ma20:
            trend_score = 25.0 if ma50 and ma20 > ma50 else 20.0
            if ema9 and ema21 and ema9 > ema21 and adx_val >= 25:
                trend_score = 25.0
        elif structure == "downtrend" and ma20 and last < ma20:
            trend_score = 25.0 if ma50 and ma20 < ma50 else 20.0
            if ema9 and ema21 and ema9 < ema21 and adx_val >= 25:
                trend_score = 25.0
        elif ma20 is not None and ma50 is not None:
            if last > ma20 > ma50 or last < ma20 < ma50:
                trend_score = 18.0
            elif last != ma20:
                trend_score = 14.0
        if (tape.get("di_bear") and structure == "uptrend") or (
            tape.get("di_bull") and structure == "downtrend"
        ):
            trend_score = min(trend_score, 12.0)
        elif adx_val >= 25 and structure in {"uptrend", "downtrend"} and not chopping:
            trend_score = max(trend_score, 20.0)

        candle_bias = tape.get("candle_bias") or "none"
        candle = tape.get("candle") or "bar"
        stoch_k = float(tape["stoch_k"] if tape.get("stoch_k") is not None else 50)
        mfi = float(tape["mfi"] if tape.get("mfi") is not None else 50)
        rsi_div = tape.get("rsi_div") or "none"
        rsi_val = tape["rsi"]
        roc = tape["roc"]
        is_long = direction == TradeDirection.LONG
        pullback = bool(tape["pullback_long"] if is_long else tape["pullback_short"])
        macd_aligned = (
            tape["macd"] > 0 and tape["macd_rising"]
            if is_long
            else tape["macd"] < 0 and not tape["macd_rising"]
        )
        continuation_candles = (
            {"bullish_engulfing", "hammer"}
            if is_long
            else {"bearish_engulfing", "shooting_star"}
        )
        opposing_candles = (
            {"bearish_engulfing", "shooting_star"}
            if is_long
            else {"bullish_engulfing", "hammer"}
        )
        opposing_divergence = "bear" if is_long else "bull"
        momentum_rsi = 40 <= rsi_val <= 65 if is_long else 35 <= rsi_val <= 60
        momentum_roc = roc > 0 if is_long else roc < 0
        fib_stoch = 20 <= stoch_k <= 45 if is_long else 55 <= stoch_k <= 80
        exhausted = (stoch_k > 80 or mfi > 80) if is_long else (stoch_k < 20 or mfi < 20)
        if chasing or candle in opposing_candles or rsi_div == opposing_divergence:
            momentum_score = 6.0
        elif (
            (candle in continuation_candles and pullback)
            or (tape.get("fib_value") and pullback and fib_stoch)
            or (momentum_rsi and momentum_roc and (pullback or macd_aligned))
        ):
            momentum_score = 25.0
        elif momentum_rsi and momentum_roc:
            momentum_score = 20.0
        elif 30 <= rsi_val <= 70:
            momentum_score = 16.0
        elif (is_long and rsi_val > 70) or (not is_long and rsi_val < 30):
            momentum_score = 4.0
        else:
            momentum_score = 8.0
        if exhausted and not pullback:
            momentum_score = min(momentum_score, 8.0)

        rel_vol = tape["rel_vol"]
        cmf = float(tape.get("cmf") or 0)
        if rel_vol >= 2.0 and tape["vol_rising"]:
            volume_score = 25.0
        elif rel_vol >= 1.5:
            volume_score = 20.0
        elif rel_vol >= 1.0:
            volume_score = 15.0
        else:
            volume_score = 8.0
        if structure == "uptrend" and tape["pct_from_high"] > -0.4 and rel_vol < 1.0:
            volume_score = min(volume_score, 10.0)
        if structure == "downtrend" and tape["pct_from_low"] < 0.4 and rel_vol < 1.0:
            volume_score = min(volume_score, 10.0)
        adverse_cmf = cmf <= -0.15 if is_long else cmf >= 0.15
        supportive_cmf = cmf >= 0.1 if is_long else cmf <= -0.1
        if adverse_cmf:
            volume_score = min(volume_score, 10.0)
        elif supportive_cmf and rel_vol >= 1.2:
            volume_score = max(volume_score, 20.0)
        if (structure == "uptrend" and mfi <= 30) or (
            structure == "downtrend" and mfi >= 70
        ):
            volume_score = min(volume_score, 12.0)

        catalyst_score = 10.0

        atr = tape["atr"]
        min_stop = last * settings.min_stop_pct
        swing_low = tape["swing_low"]
        swing_high = tape["swing_high"]

        if direction == TradeDirection.LONG:
            struct_stop = swing_low - 0.15 * atr if swing_low and swing_low < last else last - atr
            stop_dist = max(min_stop, last - struct_stop, atr)
            stop_dist = min(stop_dist, last * 0.04)
            entry, stop = last, last - stop_dist
            room_to_high = max(0.0, swing_high - last) if swing_high > last else 1.5 * stop_dist
            target = last + max(1.5 * stop_dist, room_to_high)
        else:
            struct_stop = swing_high + 0.15 * atr if swing_high and swing_high > last else last + atr
            stop_dist = max(min_stop, struct_stop - last, atr)
            stop_dist = min(stop_dist, last * 0.04)
            entry, stop = last, last + stop_dist
            room_to_low = max(0.0, last - swing_low) if swing_low < last else 1.5 * stop_dist
            target = last - max(1.5 * stop_dist, room_to_low)

        levels = SetupLevels(entry=round(entry, 4), stop=round(stop, 4), target=round(target, 4))
        rr = levels.risk_reward
        if rr >= 2.0:
            risk_score = 10.0
        elif rr >= 1.5:
            risk_score = 8.0
        elif rr >= 1.0:
            risk_score = 5.0
        else:
            risk_score = 2.0
        if chasing or chopping or candle in {"doji", "inside_bar"} or tape.get("bb_squeeze"):
            risk_score = min(risk_score, 5.0)
        if candle_bias == "bear" and direction == TradeDirection.LONG:
            risk_score = min(risk_score, 5.0)
        if candle_bias == "bull" and direction == TradeDirection.SHORT:
            risk_score = min(risk_score, 5.0)
        if rsi_div == "bear" and direction == TradeDirection.LONG:
            risk_score = min(risk_score, 5.0)
            momentum_score = min(momentum_score, 8.0)
        if rsi_div == "bull" and direction == TradeDirection.SHORT:
            risk_score = min(risk_score, 5.0)
            momentum_score = min(momentum_score, 8.0)

        scores = FactorScores(
            trend=trend_score,
            momentum=momentum_score,
            volume=volume_score,
            catalyst=catalyst_score,
            risk=risk_score,
        )
        confidence = "high" if scores.total >= 80 else "medium" if scores.total >= 60 else "low"
        why = []
        why.append(f"structure={structure}")
        if chopping:
            why.append("chop")
        if chasing:
            why.append("extended")
        if pullback:
            why.append("pullback")
        if not directional:
            why.append("no directional setup")
        if tape.get("fib_value"):
            why.append(f"fib {tape.get('fib_zone')}")
        if candle and candle != "bar":
            why.append(candle.replace("_", " "))
        if adx_val:
            why.append(f"ADX {adx_val:.0f}")
        if rsi_div != "none":
            why.append(f"RSI {rsi_div} div")
        if tape.get("bb_squeeze"):
            why.append("BB squeeze")
        return TradeSetup(
            symbol=symbol,
            market=None,
            direction=direction,
            scores=scores,
            levels=levels,
            sector=sector,
            confidence=confidence,
            memo=(
                f"Scored {scores.total:.0f}/100. Trend={trend_score}, Mom={momentum_score}, "
                f"Vol={volume_score}. {', '.join(why)}."
            ),
            context={
                "adx": adx_val,
                "chopping": chopping,
                "chasing": chasing,
                "candle": candle,
                "candle_bias": candle_bias,
                "structure": structure,
                "directional": directional,
                "rsi_div": rsi_div,
                "pullback_long": bool(tape.get("pullback_long")),
                "pullback_short": bool(tape.get("pullback_short")),
                "bb_squeeze": bool(tape.get("bb_squeeze")),
                "fib_zone": tape.get("fib_zone") or "none",
            },
        )

    def _default_setup(self, symbol: str, bars: list[Bar]) -> TradeSetup:
        price = bars[-1].close if bars else 100.0
        stop_dist = price * settings.min_stop_pct
        levels = SetupLevels(entry=price, stop=price - stop_dist, target=price + 1.5 * stop_dist)
        return TradeSetup(
            symbol=symbol,
            market=None,
            direction=TradeDirection.LONG,
            scores=FactorScores(trend=12, momentum=12, volume=12, catalyst=8, risk=6),
            levels=levels,
            confidence="low",
            memo="Insufficient data for full scoring",
        )
