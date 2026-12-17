"""Stop/target geometry so a worse fill cannot invert a take-profit."""


def levels_are_sane(direction: str, entry: float, stop: float, target: float) -> bool:
    if not entry or not stop or not target:
        return False
    if direction.upper() == "SHORT":
        return target < entry < stop
    return stop < entry < target


def rebase_levels(
    direction: str,
    fill: float,
    planned_entry: float,
    planned_stop: float,
    planned_target: float,
    min_rr: float = 1.5,
) -> tuple[float, float]:
    """Rebuild stop/target from the actual fill, keeping planned % distances and min R:R."""
    if fill <= 0:
        return float(planned_stop or 0), float(planned_target or 0)
    base = planned_entry if planned_entry and planned_entry > 0 else fill
    stop_pct = abs(base - planned_stop) / base if planned_stop else 0.02
    reward_pct = abs(planned_target - base) / base if planned_target else stop_pct * min_rr
    if stop_pct <= 0:
        stop_pct = 0.02
    if reward_pct / stop_pct < min_rr:
        reward_pct = stop_pct * min_rr
    is_long = direction.upper() != "SHORT"
    if is_long:
        stop = fill * (1 - stop_pct)
        target = fill * (1 + reward_pct)
    else:
        stop = fill * (1 + stop_pct)
        target = fill * (1 - reward_pct)
    return round(stop, 4), round(target, 4)
