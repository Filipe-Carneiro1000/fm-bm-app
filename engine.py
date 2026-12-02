"""Daily portfolio backtests, measures and Monte Carlo behind the app."""

import hashlib
import time
from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

CONFIG = {
    "start": "2007-08-31", "end": "2026-01-01", "tickers": ("SPY", "IEF"),
    "rule": "brake", "vol_target": .15, "vol_window": 21, "corr_months": 3, "corr_limit": 0.0,
    "rf": "BIL", "w_spy": 0.65, "band": 0.05, "cost": 0.0005, "review": "M",
    "start_eval": "2008-01", "end_eval": "2025-12",
}
PRICE_TICKERS = (*CONFIG["tickers"], CONFIG["rf"])
ORDER_COLUMNS = (
    "signal_date", "exec_date", "w_spy_signal", "w_spy_before_exec",
    "V_before", "V_after", "traded_SPY", "traded_IEF", "turnover", "cost",
)
STRATEGY = "65/35 band (internal check only)"
MONTHLY = "65/35 without rules"
MARKET = "SPY"
BRAKE = "The Portfolio: 65/35 with a volatility brake and a bond switch"
SAME_EXPOSURE = "Same average mix, held fixed (chosen after the fact)"
BRAKE_STRATEGIES = (BRAKE, STRATEGY, SAME_EXPOSURE, MONTHLY, MARKET)
INITIAL = (CONFIG["w_spy"], 1 - CONFIG["w_spy"], 0.)
BLOCK_MONTHS = 12
WARMUP_MONTHS = 12
OPENING_WEALTH = 100_000.
MC_SEED = 2270
TOL = 1e-12


class _NYSECalendar(AbstractHolidayCalendar):
    """Regular full-day closures in the supported 2007–2025 study window."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday,
                start_date="2022-01-01"),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def _price_structure(px, tickers):
    if not px.columns.is_unique or not set(tickers).issubset(px.columns):
        raise ValueError(f"Expected unique price columns for {tuple(tickers)}")
    idx = px.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.empty or idx.hasnans
            or idx.tz is not None or not idx.is_unique or not idx.is_monotonic_increasing
            or not idx.equals(idx.normalize())):
        raise ValueError("Prices require unique, sorted, timezone-naive daily dates")
    try:
        values = px.loc[:, list(tickers)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Prices must be numeric") from exc
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite and strictly positive")


def validate_prices(px, start=CONFIG["start"], end=CONFIG["end"], tickers=PRICE_TICKERS):
    """Validate a complete NYSE session grid. End is exclusive."""
    _price_structure(px, tickers)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if not pd.Timestamp(CONFIG["start"]) <= start < end <= pd.Timestamp(CONFIG["end"]):
        raise ValueError("Price coverage validation is supported for August 2007 through December 2025")
    regular = _NYSECalendar().holidays(start, end)
    exceptional = pd.to_datetime(["2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"])
    expected = pd.bdate_range(start, end, inclusive="left").difference(regular.union(exceptional))
    missing, extra = expected.difference(px.index), px.index.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(
            f"Price coverage {start.date()} to {end.date()} (exclusive): "
            f"{len(missing)} missing sessions {missing.strftime('%Y-%m-%d').tolist()[:5]}, "
            f"{len(extra)} unexpected dates {extra.strftime('%Y-%m-%d').tolist()[:5]}"
        )
    return {
        "columns": tuple(tickers), "unique_sorted_dates": True, "positive": True,
        "no_nan": True, "coverage": True, "sessions": len(px),
        "first_date": px.index[0], "last_date": px.index[-1],
    }


def download_prices(start=CONFIG["start"], end=CONFIG["end"], tickers=PRICE_TICKERS):
    """Fetch adjusted Close and retry empty, incomplete, or failed requests."""
    import yfinance as yf

    tickers = (tickers,) if isinstance(tickers, str) else tuple(tickers)
    for attempt in range(4):
        try:
            data = yf.download(
                list(tickers), start=start, end=end, interval="1d", auto_adjust=True,
                progress=False, timeout=15,
            )
            if isinstance(data.columns, pd.MultiIndex):
                close_level = next(i for i in range(data.columns.nlevels)
                                   if "Close" in data.columns.get_level_values(i))
                px = data.xs("Close", axis=1, level=close_level)
            else:
                px = data[["Close"]].set_axis(tickers, axis=1)
            validate_prices(px, start, end, tickers)
            px = px.loc[:, list(tickers)].rename_axis(index="Date", columns=None)
            px.attrs["price_source"] = "Yahoo Finance adjusted closes"
            return px
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise ValueError(f"Yahoo Finance failed for {tickers}, {start} to {end}: {last_error}") from last_error


def load_snapshot(path):
    """Read a validated adjusted-close CSV whose first column contains session dates."""
    px = pd.read_csv(path, index_col=0, parse_dates=True, float_precision="round_trip")
    validate_prices(px)
    px = px.loc[:, list(PRICE_TICKERS)].rename_axis("Date")
    px.attrs["price_source"] = "Frozen adjusted-close snapshot"
    return px


def _evaluation_grid(px, start_eval, end_eval):
    start, end = pd.Period(start_eval, freq="M"), pd.Period(end_eval, freq="M")
    if start > end:
        raise ValueError("Evaluation start must precede or equal the final month")
    months = px.index.to_period("M")
    month_closes = px.index[~months.duplicated(keep="last")]
    expected = pd.period_range(start - 1, end, freq="M")
    closes = month_closes[month_closes.to_period("M").isin(expected)]
    if not closes.to_period("M").equals(expected):
        raise ValueError("Missing evaluation month or prior-month base")
    return px.loc[closes[0]:closes[-1]], closes


def _reset(holdings, target, cost):
    before = holdings.sum()
    if cost == 0:
        return target * before
    low, high = 0.0, before
    for _ in range(54):
        middle = (low + high) / 2
        traded = np.abs(target * middle - holdings).sum()
        if middle + cost * traded > before:
            high = middle
        else:
            low = middle
    return target * ((low + high) / 2)


def simulate(px, rule="band", band=CONFIG["band"], cost=CONFIG["cost"],
             review=CONFIG["review"], start_eval=CONFIG["start_eval"], end_eval=CONFIG["end_eval"],
             w_spy=CONFIG["w_spy"], *, vol_target=CONFIG["vol_target"], vol_window=CONFIG["vol_window"]):
    """Run on daily closes from a target-weight base (65/35 by default). Evaluation endpoints are inclusive months.

    review: "M" checks the band at each month-end close, "Q" at quarter-end closes, "D" at every close.
    Whatever the frequency, an order placed at a close executes at the next session's close.

    For inherited subperiod holdings, simulate the whole history and slice its returns.
    Order amounts are signed USD per starting dollar. Turnover divides both legs'
    gross traded value by pre-trade wealth. Daily weights reflect the close after execution.
    """
    if rule == "brake":
        return simulate_brake(px, vol_target=vol_target, vol_window=vol_window, band=band, cost=cost,
                              start_eval=start_eval, end_eval=end_eval, review=review, base_weight=w_spy)
    if rule not in {"band", "calendar", "buyhold"} or review not in {"D", "M", "Q"}:
        raise ValueError("Use brake/band/calendar/buyhold and daily (D), monthly (M) or quarterly (Q) review")
    if not 0 <= band <= 1 or not 0 <= cost < 1 or not 0 < w_spy < 1:
        raise ValueError("Band must be in [0, 1], cost in [0, 1) and the SPY target in (0, 1)")
    _price_structure(px, CONFIG["tickers"])
    prices, closes = _evaluation_grid(px, start_eval, end_eval)
    relatives = (1 + prices.loc[:, list(CONFIG["tickers"])].astype(float).pct_change()).to_numpy()
    target = np.array([w_spy, 1 - w_spy])
    review_dates = {
        "D": set(prices.index[1:]),
        "M": set(closes[1:]),
        "Q": set(closes[1:][closes[1:].month % 3 == 0]),
    }[review]
    holdings = target.copy()
    history = [holdings.copy()]
    orders = []
    pending = None
    for date, relative in zip(prices.index[1:], relatives[1:]):
        holdings = holdings * relative
        before = holdings.sum()
        if pending is not None:
            signal_date, signal_weight = pending
            weight_before = holdings[0] / before
            after_holdings = _reset(holdings, target, cost)
            trade = after_holdings - holdings
            gross = np.abs(trade).sum()
            orders.append((signal_date, date, signal_weight, weight_before, before,
                           after_holdings.sum(), *trade, gross / before, cost * gross))
            holdings = after_holdings
            pending = None
        history.append(holdings)
        weight = holdings[0] / holdings.sum()
        if date in review_dates and (
            rule == "calendar" or (rule == "band" and abs(weight - target[0]) >= band - 1e-12)
        ):
            pending = (date, weight)

    positions = pd.DataFrame(history, index=prices.index, columns=CONFIG["tickers"])
    wealth = positions.sum(axis=1).rename("wealth")
    weights = positions.div(wealth, axis=0)
    monthly_wealth = wealth.loc[closes]
    return {
        "daily_wealth": wealth, "daily_weights": weights, "monthly_wealth": monthly_wealth,
        "monthly_returns": monthly_wealth.pct_change().iloc[1:].rename("return"),
        "monthly_w_spy": weights.loc[closes, "SPY"],
        "orders": pd.DataFrame(orders, columns=ORDER_COLUMNS),
    }


def _asset_wealth(px, ticker, start_eval, end_eval):
    _price_structure(px, (ticker,))
    _, closes = _evaluation_grid(px, start_eval, end_eval)
    prices = px.loc[closes, ticker].astype(float)
    return prices / prices.iloc[0]


def spy_returns(px, start_eval=CONFIG["start_eval"], end_eval=CONFIG["end_eval"]):
    return _asset_wealth(px, "SPY", start_eval, end_eval).pct_change().iloc[1:]


def rf_returns(px, start_eval=CONFIG["start_eval"], end_eval=CONFIG["end_eval"]):
    return _asset_wealth(px, CONFIG["rf"], start_eval, end_eval).pct_change().iloc[1:]


def _drawdown(wealth):
    drawdown = (wealth.cummax() - wealth) / wealth.cummax()
    trough = drawdown.idxmax()
    peak = wealth.loc[:trough].idxmax()
    return float(drawdown.loc[trough]), peak, trough


def _wealth_from_returns(returns):
    base = (returns.index[0].to_period("M") - 1).end_time.normalize()
    return pd.concat([pd.Series([1.0], index=[base]), (1 + returns).cumprod()])


def metrics(p, b, f):
    """Monthly returns share an exact date index. Rates are unrounded decimals."""
    if (not isinstance(p.index, pd.DatetimeIndex) or not p.index.is_unique
            or not p.index.is_monotonic_increasing
            or not p.index.equals(b.index) or not p.index.equals(f.index)):
        raise ValueError("Portfolio, benchmark and cash returns must align on sorted unique dates")
    if len(p) < 2 or not np.isfinite(np.column_stack([p, b, f])).all():
        raise ValueError("Metrics require at least two finite monthly observations")
    if (p <= -1).any() or (b <= -1).any() or (f <= -1).any():
        raise ValueError("Simple returns must be greater than -100%")
    x, y, active = p - f, b - f, p - b
    scale = np.sqrt(12)
    std_x, std_active = x.std(ddof=1), active.std(ddof=1)
    beta = x.cov(y, ddof=1) / y.var(ddof=1) if y.nunique() > 1 else np.nan
    wealth = _wealth_from_returns(p)
    return {
        "ann_mean": 12 * p.mean(), "ann_vol": scale * p.std(ddof=1),
        "sharpe": scale * x.mean() / std_x if x.nunique() > 1 else np.nan,
        "alpha": 12 * (x.mean() - beta * y.mean()), "beta": beta,
        "ir": scale * active.mean() / std_active if active.nunique() > 1 else np.nan,
        "tracking_error": scale * std_active, "max_dd": _drawdown(wealth)[0],
        "cagr": wealth.iloc[-1] ** (12 / len(p)) - 1,
    }


def _trading_stats(result, start=None, end=None):
    orders = result["orders"]
    returns = result["monthly_returns"].loc[start:end]
    deviations = (result["monthly_w_spy"].loc[returns.index] - CONFIG["w_spy"]).abs()
    orders = orders.loc[orders["exec_date"].between(
        returns.index[0].to_period("M").start_time, returns.index[-1]
    )]
    years = len(returns) / 12
    return {
        "effective_trades": int(orders["turnover"].gt(1e-12).sum()),
        "turnover_per_year": orders["turnover"].sum() / years,
        "cost_bp_per_year": (orders["cost"] / orders["V_before"]).sum() * 10_000 / years,
        "mean_abs_spy_deviation": deviations.mean(),
        "max_abs_spy_deviation": deviations.max(),
    }


# ---------- Official volatility-brake strategy and experiment statistics ----------
def _brake_equity(volatility, vol_target, base=INITIAL[0]):
    with np.errstate(divide="ignore"):
        return base * np.minimum(1., vol_target / volatility)


def correlation_switch(px, dates, months=CONFIG["corr_months"], limit=CONFIG["corr_limit"]):
    """True when SPY and IEF daily returns moved together (correlation > limit) over the current calendar
    month to date and the previous months-1 months, up to each review close. Then bonds stop hedging
    stocks, so the bond weight is held in T-bills instead."""
    returns = px[["SPY", "IEF"]].pct_change()
    periods = returns.index.to_period("M")
    out = {}
    for date in dates:
        first = date.to_period("M") - (months - 1)
        window = returns.loc[(periods >= first) & (returns.index <= date)].dropna()
        out[date] = window["SPY"].corr(window["IEF"]) > limit
    return pd.Series(out, dtype=bool)


def _outside_band(weight, target, band):
    return abs(weight - target) >= band - TOL


def simulate_brake(px, *, vol_target=CONFIG["vol_target"], vol_window=CONFIG["vol_window"],
                   band=CONFIG["band"], cost=CONFIG["cost"], start_eval=CONFIG["start_eval"],
                   end_eval=CONFIG["end_eval"], review=CONFIG["review"], base_weight=CONFIG["w_spy"],
                   corr_switch=True):
    """Signal at each review close (M month-ends, Q quarter-ends, D every session); execute at the next close.

    SPY target = base_weight × min(1, vol_target / volatility of the last vol_window sessions up to the
    review close); IEF = 1 − base_weight, or 0 when the correlation switch is on; BIL the rest.
    "Target moved" compares with the previous review; a switch flip also forces a trade.
    """
    if (vol_window not in (21, 63) or not 0 < vol_target or not np.isfinite(vol_target)
            or not 0 <= band <= 1 or not 0 <= cost < 1 or review not in {"D", "M", "Q"}
            or not 0 < base_weight < 1):
        raise ValueError("Use a 21/63-session window, a positive volatility target, D/M/Q review, "
                         "a base weight in (0, 1), and valid band and cost")
    prices, closes = _evaluation_grid(px, start_eval, end_eval)
    _price_structure(px, PRICE_TICKERS)
    spy = px.loc[:closes[-1], "SPY"]
    month_ends = spy.index[~spy.index.to_period("M").duplicated(keep="last")]
    reviews = {"M": month_ends, "Q": month_ends[month_ends.month % 3 == 0], "D": spy.index}[review]
    volatility = spy.pct_change().rolling(vol_window).std(ddof=1).loc[reviews] * np.sqrt(252)
    equity = _brake_equity(volatility, vol_target, base_weight)
    dates = reviews[reviews >= closes[0]]
    # Quarterly review may lack the prior quarter's target in the warm-up; that comparison is then skipped.
    if equity.loc[dates].isna().any() or (review != "Q" and pd.isna(equity.shift().loc[closes[0]])):
        raise ValueError("Insufficient warm-up for the opening or prior review brake target")
    switch = (correlation_switch(px, reviews[reviews >= closes[0] - pd.offsets.MonthEnd(3)])
              if corr_switch else pd.Series(False, index=reviews))
    switch = switch.reindex(reviews, fill_value=False)
    bonds = (1 - base_weight) * ~switch
    signals = pd.DataFrame({"SPY": equity, "IEF": bonds, "BIL": 1 - equity - bonds,
                            "active": volatility.gt(vol_target), "switch": switch,
                            "forced": _outside_band(equity, equity.shift(), band)
                            | (switch != switch.shift(fill_value=switch.iloc[0]))}).loc[dates].copy()
    return _simulate_brake_or_mix(prices, closes, signals, (base_weight, 1 - base_weight, 0.), cost, band)


def same_exposure_weights(brake):
    """Match the Portfolio's realised evaluation month-end exposure with fixed weights."""
    stock, bonds = brake["daily_weights"].loc[brake["monthly_returns"].index, ["SPY", "IEF"]].mean()
    return np.array([stock, bonds, 1 - stock - bonds])


def simulate_same_exposure(px, weights, cost=CONFIG["cost"],
                           start_eval=CONFIG["start_eval"], end_eval=CONFIG["end_eval"]):
    """Rebalance the ex-post benchmark on the same calendar as 65/35 without rules."""
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (len(PRICE_TICKERS),) or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isclose(weights.sum(), 1., atol=TOL, rtol=0)
            or not 0 <= cost < 1):
        raise ValueError("Fixed weights must be nonnegative and sum to 1; cost must be in [0, 1)")
    prices, closes = _evaluation_grid(px, start_eval, end_eval)
    _price_structure(prices, PRICE_TICKERS)
    signals = pd.DataFrame(np.broadcast_to(weights, (len(closes) - 1, len(PRICE_TICKERS))),
                           index=closes[1:], columns=PRICE_TICKERS)
    signals = signals.assign(active=False, forced=True)
    return _simulate_brake_or_mix(prices, closes, signals, weights, cost, None)


def _simulate_brake_or_mix(prices, closes, signals, initial, cost, band):
    relatives = 1 + prices.loc[:, list(PRICE_TICKERS)].pct_change()
    holdings = np.array(initial)
    history = []
    orders = []
    decisions = []
    pending = None
    for date, relative in zip(prices.index, relatives.to_numpy()):
        if date != closes[0]:
            holdings = holdings * relative
        if pending is not None:
            signal_date, signal_weight, target = pending
            before = holdings.sum()
            after = _reset(holdings, target, cost)
            traded = after - holdings
            gross = np.abs(traded).sum()
            orders.append((signal_date, date, signal_weight, holdings[0] / before,
                           before, after.sum(), *traded, gross / before, cost * gross))
            holdings = after
            pending = None
        history.append(holdings)
        if date in signals.index:
            signal = signals.loc[date]
            weight = holdings[0] / holdings.sum()
            bond_weight = holdings[1] / holdings.sum()
            trade = signal["forced"] or (band is not None and (_outside_band(weight, signal["SPY"], band)
                                                               or _outside_band(bond_weight, signal["IEF"], band)))
            decisions.append(trade)
            if trade:
                pending = (date, weight, signal.loc[list(PRICE_TICKERS)].to_numpy(dtype=float))

    signals["trade"] = decisions
    positions = pd.DataFrame(history, index=prices.index, columns=PRICE_TICKERS)
    wealth = positions.sum(axis=1).rename("wealth")
    weights = positions.div(wealth, axis=0)
    monthly = wealth.loc[closes]
    order_columns = (*ORDER_COLUMNS[:6], *(f"traded_{t}" for t in PRICE_TICKERS), "turnover", "cost")
    return {
        "daily_wealth": wealth, "daily_weights": weights, "monthly_wealth": monthly,
        "monthly_returns": monthly.pct_change().iloc[1:].rename("return"),
        "monthly_w_spy": weights.loc[closes, "SPY"],
        "orders": pd.DataFrame(orders, columns=order_columns), "signals": signals,
    }


def brake_portfolios(px):
    results = {
        STRATEGY: simulate(px),
        BRAKE: simulate(px, rule=CONFIG["rule"]),
        MONTHLY: simulate(px, rule="calendar"),
    }
    results[SAME_EXPOSURE] = simulate_same_exposure(px, same_exposure_weights(results[BRAKE]))
    return results


def brake_backtest(px, portfolios=None):
    """Build the five strategy rows. Rates are decimals except trading cost (bp/year)."""
    return _backtest_table(px, brake_portfolios(px) if portfolios is None else portfolios)


def _backtest_table(px, results):
    base = results[STRATEGY]["monthly_wealth"].index[0]
    market = spy_returns(px)
    cash = rf_returns(px.loc[base:])
    monthly = results[MONTHLY]["monthly_returns"]
    rows = {}
    for name in BRAKE_STRATEGIES:
        result = results.get(name)
        returns = market if result is None else result["monthly_returns"]
        wealth = _asset_wealth(
            px, "SPY", CONFIG["start_eval"], CONFIG["end_eval"]
        ) if result is None else result["monthly_wealth"]
        row = metrics(returns, market, cash)
        implementation = metrics(returns, monthly, cash)
        row["ir_vs_spy"] = row.pop("ir")
        row["tracking_error_vs_monthly"] = implementation["tracking_error"]
        row.pop("tracking_error")
        row["ir_vs_monthly"] = implementation["ir"]
        trades = _trading_stats(result) if result is not None else {
            "effective_trades": 0, "cost_bp_per_year": 0.,
        }
        signals = result.get("signals") if result is not None else None
        rows[name] = {
            "final_wealth": wealth.iloc[-1], "cagr": row.pop("cagr"), **row,
            **{f"return_{year}": (1 + returns.loc[year]).prod() - 1 for year in ("2008", "2020", "2022")},
            "trades": trades["effective_trades"], "cost_bp_per_year": trades["cost_bp_per_year"],
            "avg_spy_weight": 1. if result is None else result["monthly_w_spy"].loc[returns.index].mean(),
            "brake_months": int(signals["active"].iloc[:-1].sum()) if name == BRAKE else None,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("strategy")


@dataclass(frozen=True)
class MonteCarlo:
    """One set of draws and wealth indexed by path, strategy, evaluation month."""

    block_starts: np.ndarray
    wealth: np.ndarray
    strategies: tuple[str, ...] = BRAKE_STRATEGIES
    seed: int = MC_SEED

    def table(self):
        final = self.wealth[:, :, -1]
        p05, median, p95 = np.quantile(final, [.05, .50, .95], axis=0)
        drawdown = 1 - self.wealth / np.maximum.accumulate(self.wealth, axis=2)
        monthly = final[:, [self.strategies.index(MONTHLY)]]
        return pd.DataFrame({
            "median_final": median,
            "p05_final": p05,
            "p95_final": p95,
            "p_loss": (final < OPENING_WEALTH).mean(axis=0),
            "p_drawdown_gt_20pct": (drawdown.max(axis=2) > .20).mean(axis=0),
            "p_beat_monthly": (final > monthly).mean(axis=0),
        }, index=pd.Index(self.strategies, name="strategy"))


def _monthly_blocks(px):
    start = CONFIG["start_eval"]
    end = min(str(px.index[-1].to_period("M")), CONFIG["end_eval"])
    prices, _ = _evaluation_grid(px, start, end)
    _price_structure(prices, PRICE_TICKERS)
    returns = prices.loc[:, list(PRICE_TICKERS)].pct_change().iloc[1:]
    groups = [month.to_numpy() for _, month in returns.groupby(returns.index.to_period("M"))]
    if len(groups) < BLOCK_MONTHS or 2 * min(map(len, groups)) < CONFIG["vol_window"]:
        raise ValueError("Bootstrap requires twelve source months and 21 sessions across any two months")
    return groups


def _volatility_lookup(groups):
    """Annualised volatility for each pair of consecutive sampled months."""
    window_days = CONFIG["vol_window"]
    result = np.empty((len(groups), len(groups)))
    tails = np.stack([month[-(window_days // 2):, 0] for month in groups])
    for index, current in enumerate(groups):
        series = current[-window_days:, 0]
        needed = window_days - len(series)
        window = np.concatenate(
            [tails[:, tails.shape[1] - needed:], np.broadcast_to(series, (len(groups), len(series)))],
            axis=1,
        )
        result[:, index] = window.std(axis=1, ddof=1) * np.sqrt(252)
    return result


def _correlation_switch_paths(groups, sampled, months=CONFIG["corr_months"], limit=CONFIG["corr_limit"]):
    """Switch state at each sampled month-end: correlation of SPY and IEF daily returns over that month and
    the previous months-1 sampled months (the same calendar-month window as the backtest)."""
    moments = np.array([[len(m), m[:, 0].sum(), m[:, 1].sum(), (m[:, 0] ** 2).sum(), (m[:, 1] ** 2).sum(),
                         (m[:, 0] * m[:, 1]).sum()] for m in groups])
    per_month = moments[sampled]  # paths × months × 6
    window = np.cumsum(per_month, axis=1)
    window[:, months:] -= window[:, :-months].copy()
    n, sx, sy, sxx, syy, sxy = np.moveaxis(window, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
    switch = corr > limit
    switch[:, :months - 1] = False  # incomplete windows are never used: signals start after the warm-up
    return switch


def _batch_reset(holdings, target, cost):
    """Solve the engine's self-financing equation for many paths at once.

    With the trade signs fixed the equation is linear. Use the engine's
    bisection for rows where fees change one of those signs.
    """
    before = holdings.sum(axis=1, keepdims=True)
    signs = np.sign(target * before - holdings)
    net = (before + cost * (signs * holdings).sum(axis=1, keepdims=True)) / (
        1 + cost * (signs * target).sum(axis=1, keepdims=True)
    )
    after = target * net
    for row in np.flatnonzero((np.sign(after - holdings) != signs).any(axis=1)):
        after[row] = _reset(holdings[row], target[row], cost)
    return after


def monte_carlo(px, *, paths=10_000, seed=MC_SEED, horizon_months=120, exposure_weights=None):
    """Bootstrap joint daily returns in non-wrapping 12-calendar-month blocks.

    Sampling the three assets together preserves cross-asset dependence, and
    contiguous blocks retain volatility clustering and crisis sequences within
    each block. Twelve months keep up to a year of observed timing, while
    leaving 205 eligible starts in 2008–2025. Block joins break that dependence
    and the simulations can only recombine market conditions in the source data.

    Month-end wealth needs only the first session's relative and the product
    of the remaining relatives. Existing holdings earn the first session before
    a trade. Only the subsequent relatives apply to the new target. The first
    12 months supply signals and do not affect opening capital.
    """
    if paths < 1 or horizon_months < 1:
        raise ValueError("Paths and evaluation months must be positive")
    groups = _monthly_blocks(px)
    count = WARMUP_MONTHS + horizon_months
    blocks = (count + BLOCK_MONTHS - 1) // BLOCK_MONTHS
    starts = np.random.default_rng(seed).integers(len(groups) - BLOCK_MONTHS + 1, size=(paths, blocks))
    sampled = (starts[..., None] + np.arange(BLOCK_MONTHS)).reshape(paths, -1)[:, :count]

    first = np.stack([1 + month[0] for month in groups])
    remaining = np.stack([(1 + month[1:]).prod(axis=0) for month in groups])
    spy_closes = (first[:, 0] * remaining[:, 0])[sampled].cumprod(axis=1)
    volatility = _volatility_lookup(groups)
    equity = _brake_equity(volatility[sampled[:, :-1], sampled[:, 1:]], CONFIG["vol_target"])
    equity = np.pad(equity, ((0, 0), (1, 0)), constant_values=np.nan)
    switch = _correlation_switch_paths(groups, sampled)
    if exposure_weights is None:
        exposure_weights = same_exposure_weights(simulate_brake(px))
    targets_at_start = [INITIAL, INITIAL, exposure_weights, INITIAL]
    holdings = np.broadcast_to(targets_at_start, (paths, 4, len(PRICE_TICKERS))).copy()
    fixed_target = np.broadcast_to(INITIAL, (paths, len(PRICE_TICKERS)))
    equal_target = np.broadcast_to(exposure_weights, fixed_target.shape)
    wealth = np.ones((paths, len(BRAKE_STRATEGIES), horizon_months + 1))
    band = CONFIG["band"]
    for month in range(WARMUP_MONTHS, count):
        output_month = month - WARMUP_MONTHS + 1
        source = sampled[:, month]
        signal_month = month - 1
        equity_target = equity[:, signal_month]
        bond_target = np.where(switch[:, signal_month], 0., INITIAL[1])
        brake_target = fixed_target.copy()
        brake_target[:, 0] = equity_target
        brake_target[:, 1] = bond_target
        brake_target[:, 2] = 1 - equity_target - bond_target
        equity_weight = holdings[:, :, 0] / holdings.sum(axis=2)
        bond_weight = holdings[:, 0, 1] / holdings[:, 0].sum(axis=1)
        calendar_reset = np.full(paths, output_month > 1)
        decisions = (
            _outside_band(equity_weight[:, 0], equity_target, band)
            | _outside_band(bond_weight, bond_target, band)
            | _outside_band(equity_target, equity[:, signal_month - 1], band)
            | (switch[:, signal_month] != switch[:, signal_month - 1]),
            _outside_band(equity_weight[:, 1], INITIAL[0], band) & calendar_reset,
            calendar_reset,
            calendar_reset,
        )
        targets = (brake_target, fixed_target, equal_target, fixed_target)
        holdings *= first[source, None, :]
        for i, (trade, target) in enumerate(zip(decisions, targets)):
            holdings[trade, i] = _batch_reset(holdings[trade, i], target[trade], CONFIG["cost"])
        holdings *= remaining[source, None, :]
        wealth[:, :-1, output_month] = holdings.sum(axis=2)
        wealth[:, -1, output_month] = spy_closes[:, month] / spy_closes[:, WARMUP_MONTHS - 1]
    return MonteCarlo(starts, wealth * OPENING_WEALTH, seed=seed)


def _sharpe(excess):
    return excess.mean(axis=-1) / excess.std(axis=-1, ddof=1)


def memmel_test(left, right):
    """Two-sided Jobson–Korkie comparison with Memmel's variance correction.

    Assumes jointly IID monthly excess returns. Use monthly (unannualised)
    Sharpe ratios in the test statistic.
    """
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.ndim != 1 or left.shape != right.shape or left.size < 3:
        raise ValueError("Sharpe comparison requires at least three paired observations")
    a, b = _sharpe(left), _sharpe(right)
    rho = np.corrcoef(left, right)[0, 1]
    variance = (2 * (1 - rho) + .5 * (a * a + b * b - 2 * a * b * rho**2)) / left.size
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Sharpe comparison requires positive estimated variance")
    z = (a - b) / sqrt(variance)
    return z, erfc(abs(z) / sqrt(2))


def sharpe_comparisons(px, results=None):
    """Compare the Portfolio using paired excess returns and common 12-month bootstrap draws."""
    results = brake_portfolios(px) if results is None else results
    start = results[BRAKE]["monthly_wealth"].index[0]
    cash = rf_returns(px.loc[start:])
    size = len(cash)
    count = (size + BLOCK_MONTHS - 1) // BLOCK_MONTHS
    starts = np.random.default_rng(MC_SEED).integers(size - BLOCK_MONTHS + 1, size=(10_000, count))
    draws = (starts[..., None] + np.arange(BLOCK_MONTHS)).reshape(len(starts), -1)[:, :size]
    brake = (results[BRAKE]["monthly_returns"] - cash).to_numpy()
    brake_boot = _sharpe(brake[draws])
    rows = []
    for comparator in (MONTHLY, SAME_EXPOSURE):
        reference = (results[comparator]["monthly_returns"] - cash).to_numpy()
        difference = _sharpe(brake) - _sharpe(reference)
        z, p = memmel_test(brake, reference)
        bootstrap = brake_boot - _sharpe(reference[draws])
        # Centre the simulated differences at zero for the two-sided null test.
        p_boot = (1 + (abs(bootstrap - difference) >= abs(difference)).sum()) / (len(draws) + 1)
        low, high = np.quantile(bootstrap * sqrt(12), [.025, .975])
        rows.append({
            "strategy": BRAKE, "comparator": comparator, "annualised_sharpe_difference": difference * sqrt(12),
            "memmel_z": z, "memmel_p_two_sided": p, "memmel_significant_5pct": p < .05,
            "bootstrap_p_two_sided": p_boot, "bootstrap_significant_5pct": p_boot < .05,
            "bootstrap_ci95_low": low, "bootstrap_ci95_high": high,
        })
    return pd.DataFrame(rows)


def brake_vs_exposure(px, results, historical, simulation):
    """Return the Portfolio-versus-same-mix historical and paired simulation comparisons."""
    names = [BRAKE, SAME_EXPOSURE]
    bt_columns = ["max_dd", "return_2008", "return_2020", "return_2022", "ann_vol", "sharpe"]
    simulated = simulation.table()
    mc_columns = ["p05_final", "median_final", "p_drawdown_gt_20pct"]
    summary = pd.concat({
        "Backtest": historical.loc[names, bt_columns].T,
        "Monte Carlo": simulated.loc[names, mc_columns].T,
    }, names=["sample", "metric"])
    base = results[BRAKE]["monthly_wealth"].index[0]
    cash = rf_returns(px.loc[base:])
    relative = metrics(results[BRAKE]["monthly_returns"], results[SAME_EXPOSURE]["monthly_returns"], cash)
    for metric in ("ir", "tracking_error"):
        summary.loc[("Backtest", f"{metric}_vs_same_mix"), BRAKE] = relative[metric]
    final = simulation.wealth[:, :, -1]
    brake = final[:, simulation.strategies.index(BRAKE)]
    benchmark = final[:, simulation.strategies.index(SAME_EXPOSURE)]
    summary.loc[("Monte Carlo", "p_final_above_same_mix"), BRAKE] = (brake > benchmark).mean()
    return summary.sort_index(level=0, sort_remaining=False)


def monte_carlo_robustness(px, baseline=None, *, exposure_weights=None, horizon_months=120):
    """Repeat the published bootstrap under the two seeds and reduced path count."""
    if exposure_weights is None:
        exposure_weights = same_exposure_weights(simulate_brake(px))
    if baseline is None:
        baseline = monte_carlo(px, horizon_months=horizon_months, exposure_weights=exposure_weights).table()
    runs = {
        (seed, paths): monte_carlo(px, seed=seed, paths=paths, horizon_months=horizon_months,
                                  exposure_weights=exposure_weights).table()
        for seed, paths in ((1, 10_000), (42, 10_000), (MC_SEED, 2_000))
    }
    table = pd.concat(runs, names=["seed", "paths"])
    return table.join(table.sub(baseline, level="strategy").abs().add_prefix("abs_change_"))


def price_panel_metadata(px, source=None):
    """Identify the actual adjusted price panel, including the warm-up.

    Hash canonical ticker order and little-endian nanosecond dates and float64 prices.
    """
    _price_structure(px, PRICE_TICKERS)
    dates = px.index.to_numpy(dtype="datetime64[ns]").astype("<i8")
    prices = px.loc[:, list(PRICE_TICKERS)].to_numpy(dtype="<f8")
    digest = hashlib.sha256(dates.tobytes() + prices.tobytes(order="C")).hexdigest()
    return {
        "price_source": source or px.attrs.get("price_source", "Caller-provided adjusted closes"),
        "price_panel_sha256": digest,
        "first_session": px.index[0].date().isoformat(),
        "last_session": px.index[-1].date().isoformat(),
        "daily_sessions": len(px),
    }


def published_results(px, *, source=None, portfolios=None, simulation=None, robustness=None):
    """Full-precision official results. Pass precomputed simulations to reuse them."""
    portfolios = brake_portfolios(px) if portfolios is None else portfolios
    historical = brake_backtest(px, portfolios)
    weights = same_exposure_weights(portfolios[BRAKE])
    if simulation is None:
        simulation = monte_carlo(px, exposure_weights=weights)
    rows = []

    def add(section, series, measure, value):
        rows.append((section, series, measure, value))

    for strategy, metrics_row in historical.iterrows():
        for metric, value in metrics_row.items():
            add("Backtest", strategy, metric, value)
        daily = (portfolios[strategy]["daily_wealth"] if strategy in portfolios else
                 px.loc[portfolios[BRAKE]["daily_wealth"].index, MARKET])
        daily = daily / daily.iloc[0]
        drawdown, peak, trough = _drawdown(daily)
        add("Wealth", strategy, "worst_daily_drawdown", drawdown)
        add("Wealth", strategy, "daily_drawdown_peak", peak.date().isoformat())
        add("Wealth", strategy, "daily_drawdown_trough", trough.date().isoformat())

    for ticker, weight in zip(PRICE_TICKERS, weights):
        add("Benchmark weights", SAME_EXPOSURE, ticker, weight)
    for strategy, metrics_row in simulation.table().iterrows():
        for metric, value in metrics_row.items():
            add("Monte Carlo", strategy, metric, value)

    relative = brake_vs_exposure(px, portfolios, historical, simulation)
    for metric in ("ir_vs_same_mix", "tracking_error_vs_same_mix"):
        add("Portfolio vs same average mix", BRAKE, metric, relative.loc[("Backtest", metric), BRAKE])
    add("Portfolio vs same average mix", BRAKE, "p_final_above_same_mix", relative.loc[("Monte Carlo", "p_final_above_same_mix"), BRAKE])

    for test in sharpe_comparisons(px, portfolios).to_dict("records"):
        test.pop("strategy")
        comparator = test.pop("comparator")
        for metric, value in test.items():
            add("Sharpe difference", comparator, metric, value)

    if robustness is not None:
        for (seed, paths, strategy), metrics_row in robustness.iterrows():
            for metric, value in metrics_row.items():
                add(f"MC robustness · seed {seed}, paths {paths}", strategy, metric, value)

    for key, value in price_panel_metadata(px, source).items():
        add("Data", "Price panel", key, value)
    add("Data", "Price panel", "monthly_observations", len(portfolios[BRAKE]["monthly_returns"]))
    for key in ("rule", "start", "end", "start_eval", "end_eval", "w_spy", "band", "cost", "vol_target", "vol_window"):
        add("Assumptions", BRAKE, key, CONFIG[key])
    for key, value in {"seed": simulation.seed, "block_months": BLOCK_MONTHS, "warmup_months": WARMUP_MONTHS,
                       "paths": len(simulation.block_starts), "horizon_months": simulation.wealth.shape[2] - 1,
                       "opening_wealth": OPENING_WEALTH}.items():
        add("MC design", BRAKE, key, value)
    orders = portfolios[BRAKE]["orders"]
    if not orders.empty:
        for metric, value in orders.iloc[0].items():
            add("First order", BRAKE, metric, value)
    table = pd.DataFrame(rows, columns=["section", "series", "measure", "value"])
    return table[table["series"] != STRATEGY].reset_index(drop=True)  # the plain band is only an engine check
