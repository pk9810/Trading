"""Price-structure helpers shared by scoring and the technical desk."""


def sma(values: list[float], window: int) -> float | None:
    if len(values) < window or window <= 0:
        return None
    return sum(values[-window:]) / window


def ema(values: list[float], period: int) -> float | None:
    if len(values) < period or period <= 0:
        return None
    k = 2 / (period + 1)
    val = sum(values[:period]) / period
    for x in values[period:]:
        val = x * k + val * (1 - k)
    return val


def rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(-period, 0):
        delta = closes[i] - closes[i - 1]
        if delta >= 0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def efficiency_ratio(closes: list[float], window: int = 20) -> float:
    """0 = chop, 1 = straight trend. Kaufman ER."""
    if len(closes) < window + 1:
        return 0.0
    net = abs(closes[-1] - closes[-window])
    path = sum(abs(closes[i] - closes[i - 1]) for i in range(-window + 1, 0))
    path += abs(closes[-window] - closes[-window - 1]) if len(closes) > window else 0
    if path <= 0:
        return 0.0
    return min(1.0, net / path)


def vwap(high: list[float], low: list[float], close: list[float], volume: list[float], window: int = 20) -> float | None:
    n = min(len(close), window)
    if n <= 0:
        return None
    num = 0.0
    den = 0.0
    for i in range(-n, 0):
        typical = (high[i] + low[i] + close[i]) / 3
        vol = volume[i] if i < len(volume) else 0.0
        num += typical * vol
        den += vol
    return num / den if den else close[-1]


def macd_hist(closes: list[float]) -> tuple[float, float]:
    """Returns (histogram, prior histogram). Positive and rising = momentum on."""
    if len(closes) < 35:
        return 0.0, 0.0
    fast = ema(closes, 12)
    slow = ema(closes, 26)
    if fast is None or slow is None:
        return 0.0, 0.0
    line = fast - slow
    prior_fast = ema(closes[:-1], 12)
    prior_slow = ema(closes[:-1], 26)
    prior = (prior_fast - prior_slow) if prior_fast is not None and prior_slow is not None else line
    return line, prior


def _stdev(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return var ** 0.5


def wilder_smooth(values: list[float], period: int) -> list[float] | None:
    if period <= 0 or len(values) < period:
        return None
    out = [0.0] * len(values)
    out[period - 1] = sum(values[:period]) / period
    for i in range(period, len(values)):
        out[i] = (out[i - 1] * (period - 1) + values[i]) / period
    return out


def true_ranges(high: list[float], low: list[float], close: list[float]) -> list[float]:
    tr = [high[0] - low[0]] if high and low else []
    for i in range(1, len(close)):
        tr.append(max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])))
    return tr


def atr_wilder(high: list[float], low: list[float], close: list[float], period: int = 14) -> float | None:
    tr = true_ranges(high, low, close)
    smoothed = wilder_smooth(tr, period)
    if not smoothed:
        return None
    return smoothed[-1]


def adx(high: list[float], low: list[float], close: list[float], period: int = 14) -> dict:
    """Wilder ADX / +DI / -DI. ADX >= 25 is a real trend; < 18 is usually chop."""
    empty = {"adx": 0.0, "plus_di": 0.0, "minus_di": 0.0, "adx_ready": False}
    n = len(close)
    if n < period * 2 + 1:
        return empty
    plus_dm: list[float] = [0.0]
    minus_dm: list[float] = [0.0]
    tr = true_ranges(high, low, close)
    for i in range(1, n):
        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]
        plus_dm.append(up if up > down and up > 0 else 0.0)
        minus_dm.append(down if down > up and down > 0 else 0.0)
    atr_s = wilder_smooth(tr, period)
    plus_s = wilder_smooth(plus_dm, period)
    minus_s = wilder_smooth(minus_dm, period)
    if not atr_s or not plus_s or not minus_s:
        return empty
    dx: list[float] = [0.0] * n
    plus_di = 0.0
    minus_di = 0.0
    for i in range(period - 1, n):
        atr_i = atr_s[i] or 1e-9
        plus_di = 100.0 * plus_s[i] / atr_i
        minus_di = 100.0 * minus_s[i] / atr_i
        denom = plus_di + minus_di
        dx[i] = 100.0 * abs(plus_di - minus_di) / denom if denom else 0.0
    adx_s = wilder_smooth(dx[period - 1 :], period)
    if not adx_s:
        return empty
    return {
        "adx": round(adx_s[-1], 2),
        "plus_di": round(plus_di, 2),
        "minus_di": round(minus_di, 2),
        "adx_ready": True,
    }


def bollinger(closes: list[float], period: int = 20, k: float = 2.0) -> dict:
    empty = {"bb_mid": None, "bb_upper": None, "bb_lower": None, "pct_b": 0.5, "bb_width": 0.0, "bb_squeeze": False}
    if len(closes) < period:
        return empty
    window = closes[-period:]
    mid = sum(window) / period
    sd = _stdev(window)
    upper = mid + k * sd
    lower = mid - k * sd
    span = upper - lower
    pct_b = (closes[-1] - lower) / span if span else 0.5
    width = span / mid if mid else 0.0
    widths = []
    for i in range(period, len(closes) + 1):
        w = closes[i - period : i]
        m = sum(w) / period
        s = _stdev(w)
        widths.append((2 * k * s) / m if m else 0.0)
    median_w = sorted(widths)[len(widths) // 2] if widths else width
    squeeze = bool(width > 0 and median_w > 0 and width <= median_w * 0.75)
    return {
        "bb_mid": mid,
        "bb_upper": upper,
        "bb_lower": lower,
        "pct_b": round(pct_b, 3),
        "bb_width": round(width, 4),
        "bb_squeeze": squeeze,
    }


def stochastic(high: list[float], low: list[float], close: list[float], period: int = 14, smooth: int = 3) -> dict:
    empty = {"stoch_k": 50.0, "stoch_d": 50.0}
    if len(close) < period + smooth - 1:
        return empty
    ks: list[float] = []
    start = period - 1
    for i in range(start, len(close)):
        hh = max(high[i - period + 1 : i + 1])
        ll = min(low[i - period + 1 : i + 1])
        ks.append(100.0 * (close[i] - ll) / (hh - ll) if hh > ll else 50.0)
    k = ks[-1]
    d_window = ks[-smooth:]
    d = sum(d_window) / len(d_window)
    return {"stoch_k": round(k, 2), "stoch_d": round(d, 2)}


def money_flow_index(high: list[float], low: list[float], close: list[float], volume: list[float], period: int = 14) -> float:
    if len(close) < period + 1:
        return 50.0
    typical = [(h + l + c) / 3 for h, l, c in zip(high, low, close)]
    pos = 0.0
    neg = 0.0
    for i in range(-period, 0):
        flow = typical[i] * (volume[i] if i < len(volume) else 0.0)
        if typical[i] > typical[i - 1]:
            pos += flow
        elif typical[i] < typical[i - 1]:
            neg += flow
    if neg <= 0:
        return 100.0 if pos > 0 else 50.0
    return 100.0 - (100.0 / (1.0 + pos / neg))


def chaikin_money_flow(high: list[float], low: list[float], close: list[float], volume: list[float], period: int = 20) -> float:
    n = min(len(close), period)
    if n <= 0:
        return 0.0
    num = 0.0
    den = 0.0
    for i in range(-n, 0):
        rng = high[i] - low[i]
        clv = ((close[i] - low[i]) - (high[i] - close[i])) / rng if rng else 0.0
        vol = volume[i] if i < len(volume) else 0.0
        num += clv * vol
        den += vol
    return num / den if den else 0.0


def obv_change(close: list[float], volume: list[float], window: int = 20) -> float:
    if len(close) < 2:
        return 0.0
    obv = 0.0
    series = [0.0]
    for i in range(1, len(close)):
        vol = volume[i] if i < len(volume) else 0.0
        if close[i] > close[i - 1]:
            obv += vol
        elif close[i] < close[i - 1]:
            obv -= vol
        series.append(obv)
    look = min(window, len(series) - 1)
    if look <= 0:
        return 0.0
    base = abs(series[-look]) or 1.0
    return (series[-1] - series[-look]) / base


def rsi_divergence(high: list[float], low: list[float], close: list[float], swings: dict) -> str:
    """Price vs RSI at the last two swings. bear = HH price / LH RSI; bull = LL price / HL RSI."""
    hi_i = swings.get("last_hi_idx")
    prev_hi_i = swings.get("prev_hi_idx")
    lo_i = swings.get("last_lo_idx")
    prev_lo_i = swings.get("prev_lo_idx")
    if hi_i is None or prev_hi_i is None or hi_i == prev_hi_i:
        hi_ok = False
    else:
        hi_ok = True
    if lo_i is None or prev_lo_i is None or lo_i == prev_lo_i:
        lo_ok = False
    else:
        lo_ok = True
    if not hi_ok and not lo_ok:
        return "none"
    rsi_hi = rsi(close[: hi_i + 1]) if hi_ok else 50.0
    rsi_prev_hi = rsi(close[: prev_hi_i + 1]) if hi_ok else 50.0
    rsi_lo = rsi(close[: lo_i + 1]) if lo_ok else 50.0
    rsi_prev_lo = rsi(close[: prev_lo_i + 1]) if lo_ok else 50.0
    if hi_ok and high[hi_i] > high[prev_hi_i] and rsi_hi < rsi_prev_hi - 2:
        return "bear"
    if lo_ok and low[lo_i] < low[prev_lo_i] and rsi_lo > rsi_prev_lo + 2:
        return "bull"
    return "none"


def fib_retracement(last: float, swing_high: float, swing_low: float) -> dict:
    span = swing_high - swing_low
    empty = {
        "fib_retrace": 0.0,
        "fib_zone": "none",
        "fib_value": False,
        "fib_382": None,
        "fib_50": None,
        "fib_618": None,
    }
    if span <= 0 or last <= 0:
        return empty
    retrace = (swing_high - last) / span
    fib_382 = swing_high - 0.382 * span
    fib_50 = swing_high - 0.5 * span
    fib_618 = swing_high - 0.618 * span
    zone = "none"
    if retrace < -0.05:
        zone = "extension"
    elif retrace > 1.05:
        zone = "breakdown"
    elif abs(retrace - 0.382) <= 0.06:
        zone = "38"
    elif abs(retrace - 0.5) <= 0.06:
        zone = "50"
    elif abs(retrace - 0.618) <= 0.06:
        zone = "62"
    elif 0.35 <= retrace <= 0.65:
        zone = "value"
    elif retrace < 0.35:
        zone = "shallow"
    else:
        zone = "deep"
    return {
        "fib_retrace": round(retrace, 3),
        "fib_zone": zone,
        "fib_value": zone in {"38", "50", "62", "value"},
        "fib_382": round(fib_382, 4),
        "fib_50": round(fib_50, 4),
        "fib_618": round(fib_618, 4),
    }


def read_candle(open_: list[float], high: list[float], low: list[float], close: list[float]) -> dict:
    """Last-bar candle plus a 2-bar engulfing/inside check."""
    empty = {
        "candle": "none",
        "candle_bias": "none",
        "candle_note": "Need two bars to read candles",
        "close_in_range": 0.5,
        "rejection_low": False,
        "rejection_high": False,
        "strong_close": False,
    }
    if len(close) < 1 or len(open_) < 1:
        return empty
    o, h, l, c = open_[-1], high[-1], low[-1], close[-1]
    rng = h - l
    if rng <= 0:
        return {**empty, "candle": "doji", "candle_note": "Zero-range bar"}
    body = abs(c - o)
    upper = h - max(c, o)
    lower = min(c, o) - l
    body_pct = body / rng
    close_loc = (c - l) / rng
    bull_bar = c > o
    rejection_low = lower >= 0.55 * rng and body_pct <= 0.4 and close_loc >= 0.55
    rejection_high = upper >= 0.55 * rng and body_pct <= 0.4 and close_loc <= 0.45
    strong_close = body_pct >= 0.65 and ((bull_bar and close_loc >= 0.7) or (not bull_bar and close_loc <= 0.3))
    doji = body_pct <= 0.12

    name = "bar"
    bias = "bull" if bull_bar else "bear"
    note = f"{'Green' if bull_bar else 'Red'} body {body_pct:.0%} of range, close in {close_loc:.0%} of the bar"

    if rejection_low:
        name, bias = "hammer", "bull"
        note = f"Hammer/pin: lower wick {lower / rng:.0%} of range, close in the upper half — buyers defended"
    elif rejection_high:
        name, bias = "shooting_star", "bear"
        note = f"Shooting star: upper wick {upper / rng:.0%} of range, close in the lower half — sellers rejected"
    elif doji:
        name, bias = "doji", "none"
        note = f"Doji: body only {body_pct:.0%} of range — indecision, wait for the next close"
    elif strong_close and bull_bar:
        name, bias = "marubozu_up", "bull"
        note = f"Strong bull close: body {body_pct:.0%}, finished in the top {100 - close_loc * 100:.0f}% of the bar"
    elif strong_close and not bull_bar:
        name, bias = "marubozu_down", "bear"
        note = f"Strong bear close: body {body_pct:.0%}, finished in the bottom {close_loc * 100:.0f}% of the bar"

    if len(close) >= 2:
        po, ph, pl, pc = open_[-2], high[-2], low[-2], close[-2]
        prev_bull = pc > po
        inside = h <= ph and l >= pl
        engulf_up = (not prev_bull) and bull_bar and c >= max(po, pc) and o <= min(po, pc) and body > abs(pc - po)
        engulf_dn = prev_bull and (not bull_bar) and c <= min(po, pc) and o >= max(po, pc) and body > abs(pc - po)
        if engulf_up:
            name, bias = "bullish_engulfing", "bull"
            note = "Bullish engulfing: this green bar swallowed the prior red body — reversal at the lows"
        elif engulf_dn:
            name, bias = "bearish_engulfing", "bear"
            note = "Bearish engulfing: this red bar swallowed the prior green body — reversal at the highs"
        elif inside:
            name, bias = "inside_bar", "none"
            note = "Inside bar: range inside the prior candle — compression, not a trigger yet"

    return {
        "candle": name,
        "candle_bias": bias,
        "candle_note": note,
        "close_in_range": round(close_loc, 3),
        "rejection_low": rejection_low,
        "rejection_high": rejection_high,
        "strong_close": strong_close,
    }


def swing_points(high: list[float], low: list[float], lookback: int = 2) -> dict:
    """Most recent swing high/low and the ones before them."""
    hi_idx: list[int] = []
    lo_idx: list[int] = []
    end = len(high) - lookback
    for i in range(lookback, end):
        hwin = high[i - lookback : i + lookback + 1]
        lwin = low[i - lookback : i + lookback + 1]
        if high[i] >= max(hwin):
            hi_idx.append(i)
        if low[i] <= min(lwin):
            lo_idx.append(i)
    last_hi_idx = hi_idx[-1] if hi_idx else (len(high) - 1 if high else None)
    prev_hi_idx = hi_idx[-2] if len(hi_idx) >= 2 else last_hi_idx
    last_lo_idx = lo_idx[-1] if lo_idx else (len(low) - 1 if low else None)
    prev_lo_idx = lo_idx[-2] if len(lo_idx) >= 2 else last_lo_idx
    last_hi = high[last_hi_idx] if last_hi_idx is not None else (max(high[-20:]) if high else 0.0)
    prev_hi = high[prev_hi_idx] if prev_hi_idx is not None else last_hi
    last_lo = low[last_lo_idx] if last_lo_idx is not None else (min(low[-20:]) if low else 0.0)
    prev_lo = low[prev_lo_idx] if prev_lo_idx is not None else last_lo
    hh = last_hi > prev_hi
    hl = last_lo > prev_lo
    lh = last_hi < prev_hi
    ll = last_lo < prev_lo
    if hh and hl:
        structure = "uptrend"
    elif lh and ll:
        structure = "downtrend"
    else:
        structure = "range"
    return {
        "swing_high": last_hi,
        "swing_low": last_lo,
        "prev_high": prev_hi,
        "prev_low": prev_lo,
        "last_hi_idx": last_hi_idx,
        "prev_hi_idx": prev_hi_idx,
        "last_lo_idx": last_lo_idx,
        "prev_lo_idx": prev_lo_idx,
        "hh": hh,
        "hl": hl,
        "lh": lh,
        "ll": ll,
        "structure": structure,
    }


def read_tape(bars) -> dict:
    if not bars:
        return {}
    close = [b.close for b in bars]
    volume = [b.volume for b in bars]
    high = [b.high for b in bars]
    low = [b.low for b in bars]
    opens = [b.open for b in bars]
    last = close[-1]
    ma20 = sma(close, 20)
    ma50 = sma(close, min(50, len(close)))
    ema9 = ema(close, 9)
    ema21 = ema(close, 21)
    atr = sma([h - l for h, l in zip(high, low)], 14) or last * 0.02
    avg_vol = sma(volume, 20) or 0.0
    rel_vol = volume[-1] / avg_vol if avg_vol > 0 else 1.0
    prior_vol = sma(volume[:-1], 15) if len(volume) > 16 else avg_vol
    vol_rising = bool(avg_vol and prior_vol and avg_vol >= prior_vol * 1.05)
    er = efficiency_ratio(close, 20)
    vw = vwap(high, low, close, volume, 20)
    macd, macd_prev = macd_hist(close)
    swings = swing_points(high, low)
    dmi = adx(high, low, close)
    bb = bollinger(close)
    stoch = stochastic(high, low, close)
    mfi = money_flow_index(high, low, close, volume)
    cmf = chaikin_money_flow(high, low, close, volume)
    obv = obv_change(close, volume)
    rsi_div = rsi_divergence(high, low, close, swings)
    fib = fib_retracement(last, swings["swing_high"], swings["swing_low"])
    atr = atr if atr and atr > 0 else last * 0.02
    ext_ma = (last - ma20) / atr if ma20 else 0.0
    ext_vwap = (last - vw) / atr if vw else 0.0
    hi20 = max(high[-20:]) if high else last
    lo20 = min(low[-20:]) if low else last
    donchian_span = hi20 - lo20
    donchian_pos = (last - lo20) / donchian_span if donchian_span else 0.5
    roc = ((last - close[-10]) / close[-10] * 100) if len(close) >= 10 and close[-10] else 0.0
    ret = []
    for i in range(1, len(close)):
        if close[i - 1]:
            ret.append((close[i] - close[i - 1]) / close[i - 1])
    bar_vol = (sum(r * r for r in ret[-20:]) / max(len(ret[-20:]), 1)) ** 0.5 if ret else 0.0
    # Kept for deterministic stance compatibility. It is not a valid annualized
    # volatility estimate unless the bar timeframe and session calendar are known.
    legacy_vol_scale = bar_vol * (252 ** 0.5)
    last_range = (high[-1] - low[-1]) if high and low else 0.0
    streak = 0
    if len(close) >= 2:
        up = close[-1] >= close[-2]
        for i in range(len(close) - 1, 0, -1):
            moved_up = close[i] >= close[i - 1]
            if moved_up != up:
                break
            streak += 1
        streak = streak if up else -streak
    pullback_long = bool(ma20 and last <= ma20 + 0.6 * atr and last >= (ma50 or ma20) - 0.2 * atr)
    pullback_short = bool(ma20 and last >= ma20 - 0.6 * atr and last <= (ma50 or ma20) + 0.2 * atr)
    outside_band = bb["pct_b"] >= 1.05 or bb["pct_b"] <= -0.05
    chasing = abs(ext_ma) >= 1.8 or outside_band
    chopping = er < 0.28 or (dmi["adx_ready"] and dmi["adx"] < 18 and er < 0.38)
    di_bull = dmi["adx_ready"] and dmi["plus_di"] > dmi["minus_di"]
    di_bear = dmi["adx_ready"] and dmi["minus_di"] > dmi["plus_di"]
    candle = read_candle(opens, high, low, close)
    return {
        "last": last,
        "ma20": ma20,
        "ma50": ma50,
        "ema9": ema9,
        "ema21": ema21,
        "rsi": rsi(close),
        "roc": roc,
        "rel_vol": rel_vol,
        "atr": atr,
        "atr_pct": atr / last * 100 if last else 0.0,
        "atr_wilder": atr_wilder(high, low, close),
        "bar_vol": bar_vol * 100,
        "ann_vol": legacy_vol_scale * 100,
        "hi20": hi20,
        "lo20": lo20,
        "donchian_pos": round(donchian_pos, 3),
        "pct_from_high": (last - hi20) / hi20 * 100 if hi20 else 0.0,
        "pct_from_low": (last - lo20) / lo20 * 100 if lo20 else 0.0,
        "dist_ma20_pct": (last - ma20) / ma20 * 100 if ma20 else 0.0,
        "dist_ma50_pct": (last - ma50) / ma50 * 100 if ma50 else 0.0,
        "range_vs_atr": last_range / atr if atr else 0.0,
        "streak": streak,
        "bars": len(bars),
        "er": er,
        "vwap": vw,
        "ext_ma_atr": ext_ma,
        "ext_vwap_atr": ext_vwap,
        "macd": macd,
        "macd_rising": macd > macd_prev,
        "vol_rising": vol_rising,
        "pullback_long": pullback_long,
        "pullback_short": pullback_short,
        "chasing": chasing,
        "chopping": chopping,
        "di_bull": di_bull,
        "di_bear": di_bear,
        "mfi": round(mfi, 2),
        "cmf": round(cmf, 4),
        "obv_change": round(obv, 3),
        "rsi_div": rsi_div,
        **dmi,
        **bb,
        **stoch,
        **fib,
        **swings,
        **candle,
    }
