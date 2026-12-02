"""Daily portfolio backtests and reporting shared by the notebook and app."""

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
    "order_example_notional_usd": 100_000, "drawdown_example_notional_usd": 500_000,
    "example_spy_weight": 0.66, "example_hold_spy_weight": 0.64,
    "figure_order_month": "2020-03",  # the order annotated in Figure 2
}
PRICE_TICKERS = (*CONFIG["tickers"], CONFIG["rf"])
ORDER_COLUMNS = (
    "signal_date", "exec_date", "w_spy_signal", "w_spy_before_exec",
    "V_before", "V_after", "traded_SPY", "traded_IEF", "turnover", "cost",
)
STRATEGY = "Variant A: no brake (65/35 band)"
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
BAND_HISTORY_START = "2007-12-01"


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


def plot_series(px):
    """Month-end net wealth for the three prospectus lines, including the base."""
    band = simulate(px)
    calendar = simulate(px, rule="calendar")
    market = _asset_wealth(px, "SPY", CONFIG["start_eval"], CONFIG["end_eval"])
    return pd.DataFrame({STRATEGY: band["monthly_wealth"],
                         MONTHLY: calendar["monthly_wealth"], MARKET: market})


_PERFORMANCE_ROWS = {
    "Annualised mean return": "ann_mean", "Annualised volatility": "ann_vol",
    "Annualised Sharpe": "sharpe", "Maximum month-end drawdown": "max_dd",
    "CAGR": "cagr", "Annualised alpha vs SPY": "alpha",
    "Beta vs SPY": "beta", "Annualised IR vs SPY": "ir",
}


def performance_table(px):
    wealth = plot_series(px)
    returns, cash = wealth.pct_change().iloc[1:], rf_returns(px)
    by_market = {name: metrics(returns[name], returns[MARKET], cash) for name in wealth}
    table = pd.DataFrame({
        name: {label: values[key] for label, key in _PERFORMANCE_ROWS.items()}
        for name, values in by_market.items()
    })
    implementation = metrics(returns[STRATEGY], returns[MONTHLY], cash)
    table.loc["Annualised IR vs 65/35 without rules"] = [implementation["ir"], np.nan, np.nan]
    table.loc["Annualised tracking error vs 65/35 without rules"] = [
        implementation["tracking_error"], np.nan, np.nan,
    ]
    return table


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


def sensitivity_table(px):
    """One variable at a time. Subperiod returns inherit the full-run holdings."""
    baseline = simulate(px)
    calendar = simulate(px, rule="calendar")
    cash = rf_returns(px)
    rows = []

    def append(group, scenario, result, comparator=calendar, start=None, end=None, rf=cash):
        p = result["monthly_returns"].loc[start:end]
        b = comparator["monthly_returns"].loc[p.index]
        values = metrics(p, b, rf.loc[p.index])
        rows.append({
            "group": group, "scenario": scenario, "months": len(p),
            "cagr": values["cagr"], "sharpe": values["sharpe"], "max_dd": values["max_dd"],
            "ir_vs_monthly": values["ir"], "tracking_error_vs_monthly": values["tracking_error"],
            "monthly_cagr": metrics(b, b, rf.loc[p.index])["cagr"],
            "monthly_sharpe": metrics(b, b, rf.loc[p.index])["sharpe"],
            **_trading_stats(result, start, end),
            **{f"monthly_{key}": value for key, value in _trading_stats(comparator, start, end).items()
               if key in ("effective_trades", "turnover_per_year", "cost_bp_per_year")},
        })

    append("Subperiod", "2008–2016", baseline, start="2008", end="2016")
    append("Subperiod", "2017–2025", baseline, start="2017", end="2025")
    for bp in (0, 5, 15, 25):
        cost = bp / 10_000
        append("Cost per side", f"{bp} bp", simulate(px, cost=cost),
               simulate(px, rule="calendar", cost=cost))
    for pp in (0, 2, 5, 10):
        append("Band", f"{pp} pp", simulate(px, band=pp / 100))
    append("Risk-free proxy", "0%", baseline, rf=cash * 0)
    return pd.DataFrame(rows)


def _prospectus_derived(rows):
    """Derived comparisons and dollar illustrations printed in the prospectus."""
    source = {(section, series, measure): value for section, series, measure, value in rows}
    cost_drag_saved = (
        source["Wealth", MONTHLY, "gross_minus_net_final_wealth"]
        - source["Wealth", STRATEGY, "gross_minus_net_final_wealth"]
    )
    net_gap = source["Wealth", STRATEGY, "final_wealth"] - source["Wealth", MONTHLY, "final_wealth"]
    years = source["Data", "Yahoo Finance", "monthly_observations"] / 12
    band_trades = source["Trading", STRATEGY, "effective_trades"]
    notional = CONFIG["order_example_notional_usd"]
    drawdown_notional = CONFIG["drawdown_example_notional_usd"]
    weight = CONFIG["example_spy_weight"]
    hold_weight = CONFIG["example_hold_spy_weight"]
    target_weight = CONFIG["w_spy"]
    holdings = notional * np.array([weight, 1 - weight])
    target = np.array([target_weight, 1 - target_weight])
    after = _reset(holdings, target, CONFIG["cost"])
    band_dd = source["Wealth", STRATEGY, "worst_drawdown"]
    spy_dd = source["Wealth", MARKET, "worst_drawdown"]
    values = {
        "cagr_diff_band_minus_monthly": source["Performance", STRATEGY, "CAGR"] - source["Performance", MONTHLY, "CAGR"],
        "net_final_gap_band_minus_monthly": net_gap,
        "gross_final_gap_band_minus_monthly": (
            source["Wealth", STRATEGY, "gross_final_wealth"] - source["Wealth", MONTHLY, "gross_final_wealth"]
        ),
        "cost_drag_saved_band_vs_monthly": cost_drag_saved,
        "cost_bp_per_year_saved": source["Trading", MONTHLY, "cost_bp_per_year"] - source["Trading", STRATEGY, "cost_bp_per_year"],
        "turnover_per_year_saved": source["Trading", MONTHLY, "turnover_per_year"] - source["Trading", STRATEGY, "turnover_per_year"],
        "dd_diff_spy_minus_band": spy_dd - band_dd,
        "cagr_diff_2pp_minus_monthly": source["Band", "2 pp", "cagr"] - source["Band", "2 pp", "monthly_cagr"],
        "share_of_edge_from_costs": cost_drag_saved / net_gap if net_gap else np.nan,
        "vol_ratio_band_to_spy": source["Performance", STRATEGY, "Annualised volatility"] / source["Performance", MARKET, "Annualised volatility"],
        "band_trades_per_year": band_trades / years,
        "monthly_to_band_trade_ratio": source["Trading", MONTHLY, "effective_trades"] / band_trades if band_trades else np.nan,
        "years": years,
        "order_example_notional_usd": notional,
        "example_spy_weight": weight,
        "example_hold_spy_weight": hold_weight,
        "example_spy_deviation": weight - target_weight,
        "example_hold_spy_deviation": hold_weight - target_weight,
        "example_sell_spy_usd": holdings[0] - after[0],
        "example_buy_ief_usd": after[1] - holdings[1],
        "example_cost_usd": notional - after.sum(),
        "drawdown_example_notional_usd": drawdown_notional,
        "drawdown_example_spy_usd": spy_dd * drawdown_notional,
        "drawdown_example_band_usd": band_dd * drawdown_notional,
        "monthly_wealth_points": source["Data", "Yahoo Finance", "monthly_observations"] + 1,
    }
    for measure, field, direction in (
        ("order_example_V_before_usd", "V_before", 1),
        ("order_example_buy_spy_usd", "traded_SPY", 1),
        ("order_example_sell_ief_usd", "traded_IEF", -1),
        ("order_example_cost_usd", "cost", 1),
    ):
        values[measure] = direction * notional * source.get(("First order", STRATEGY, field), np.nan)
    return values


def published_band_results(px):
    """Archive-compatible results for the original 60/40 band."""
    px = px.loc[BAND_HISTORY_START:]
    band, calendar = simulate(px), simulate(px, rule="calendar")
    lines, table = plot_series(px), performance_table(px)
    rows = []

    def add(section, series, measure, value):
        rows.append((section, series, measure, value))

    for name in table:
        for measure, value in table[name].items():
            add("Performance", name, measure, value)
        dd, peak, trough = _drawdown(lines[name])
        add("Wealth", name, "final_wealth", lines[name].iloc[-1])
        add("Wealth", name, "worst_drawdown", dd)
        add("Wealth", name, "drawdown_peak", peak.date().isoformat())
        add("Wealth", name, "drawdown_trough", trough.date().isoformat())
        for year in ("2008", "2022"):
            returns = lines[name].pct_change().loc[year]
            add("Historical episode", name, f"{year} net return", (1 + returns).prod() - 1)
    for name, result in ((STRATEGY, band), (MONTHLY, calendar)):
        for measure, value in _trading_stats(result).items():
            add("Trading", name, measure, value)
        gross_final = simulate(px, rule="band" if name == STRATEGY else "calendar",
                               cost=0)["monthly_wealth"].iloc[-1]
        add("Wealth", name, "gross_final_wealth", gross_final)
        add("Wealth", name, "gross_minus_net_final_wealth", gross_final - lines[name].iloc[-1])
    for row in sensitivity_table(px).to_dict("records"):
        group, scenario = row.pop("group"), row.pop("scenario")
        for measure, value in row.items():
            add(group, scenario, measure, value)
    for name in ("w_spy", "band", "cost", "start", "end", "start_eval", "end_eval"):
        add("Assumptions", STRATEGY, name, BAND_HISTORY_START if name == "start" else CONFIG[name])
    add("Data", "Yahoo Finance", "monthly_observations", len(band["monthly_returns"]))
    add("Data", "Yahoo Finance", "daily_sessions", len(px))
    returns = px.loc[:, list(PRICE_TICKERS)].pct_change().iloc[1:].astype("<f8")
    digest = hashlib.sha256(returns.index.to_numpy(dtype="datetime64[ns]").astype("<i8").tobytes()
                            + returns.to_numpy().tobytes()).hexdigest()
    add("Data", "Yahoo Finance", "daily_returns_sha256", digest)
    if not band["orders"].empty:
        for measure, value in band["orders"].iloc[0].items():
            add("First order", STRATEGY, measure, value)
    for measure, value in _prospectus_derived(rows).items():
        add("Derived", STRATEGY, measure, value)
    base = band["daily_wealth"].index[0]
    spy_daily = px.loc[base:band["daily_wealth"].index[-1], MARKET]
    for name, daily_wealth in (
        (STRATEGY, band["daily_wealth"]),
        (MONTHLY, calendar["daily_wealth"]),
        (MARKET, spy_daily / spy_daily.iloc[0]),
    ):
        drawdown, peak, trough = _drawdown(daily_wealth)
        add("Wealth", name, "worst_daily_drawdown", drawdown)
        add("Wealth", name, "daily_drawdown_peak", peak.date().isoformat())
        add("Wealth", name, "daily_drawdown_trough", trough.date().isoformat())
        add("Derived", name, "daily_dd_usd_500k", drawdown * CONFIG["drawdown_example_notional_usd"])
    return pd.DataFrame(rows, columns=["section", "series", "measure", "value"])


def run_self_checks(px):
    """Executable checks from PLAN §8, suitable for a standalone notebook cell."""
    validate_prices(px)
    net = simulate(px)
    weights, orders = net["daily_weights"], net["orders"]
    np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)
    assert weights.ge(0).all().all() and net["daily_wealth"].gt(0).all()
    assert not orders.empty
    traded = orders[["traded_SPY", "traded_IEF"]]
    np.testing.assert_allclose(orders["V_before"] - orders["V_after"], orders["cost"], atol=1e-12)
    np.testing.assert_allclose(traded.sum(axis=1), -orders["cost"], atol=1e-12)
    np.testing.assert_allclose(traded.abs().sum(axis=1) * CONFIG["cost"], orders["cost"], atol=1e-12)
    session_numbers = px.index.get_indexer(orders["exec_date"])
    np.testing.assert_array_equal(px.index[session_numbers - 1], orders["signal_date"])

    gross = simulate(px, cost=0)
    assert gross["orders"]["cost"].eq(0).all()
    np.testing.assert_allclose(gross["orders"]["V_before"], gross["orders"]["V_after"], atol=1e-12)
    for rule in ("band", "calendar"):
        gross_run = simulate(px, rule=rule, cost=0)
        daily_returns = 1 + px.loc[gross_run["daily_wealth"].index, list(CONFIG["tickers"])].pct_change()
        strategy_relatives = (daily_returns * gross_run["daily_weights"].shift()).sum(axis=1).iloc[1:]
        np.testing.assert_allclose(strategy_relatives.cumprod(), gross_run["daily_wealth"].iloc[1:],
                                   rtol=0, atol=1e-10)

    hold = simulate(px, rule="buyhold")
    assert hold["orders"].empty and hold["orders"]["cost"].sum() == 0
    holdings = px.loc[hold["daily_wealth"].index, list(CONFIG["tickers"])]
    weights_at_start = np.array([CONFIG["w_spy"], 1 - CONFIG["w_spy"]])
    np.testing.assert_allclose(hold["daily_wealth"], (holdings / holdings.iloc[0]) @ weights_at_start,
                               rtol=0, atol=1e-10)
    zero_band, calendar = simulate(px, band=0), simulate(px, rule="calendar")
    pd.testing.assert_frame_equal(zero_band["orders"], calendar["orders"])
    pd.testing.assert_series_equal(zero_band["daily_wealth"], calendar["daily_wealth"])

    w, b = CONFIG["w_spy"], CONFIG["band"]
    for boundary, expected in ((w + b, 1), (w + b - 0.0001, 0), (w - b, 1)):
        ratio = boundary / (1 - boundary) * ((1 - CONFIG["w_spy"]) / CONFIG["w_spy"])
        mini = pd.DataFrame(
            {"SPY": [1, ratio, 1.10], "IEF": 1.0},
            index=pd.to_datetime(["2007-12-31", "2008-01-31", "2008-02-01"]),
        )
        assert len(simulate(mini, start_eval="2008-01", end_eval="2008-02")["orders"]) == expected

    cutoff = pd.Timestamp("2016-12-30")
    altered = px.copy()
    altered.loc[altered.index > cutoff, "SPY"] *= 1.3
    # A still-pending signal is observable in the log through its later execution.
    changed = simulate(altered)
    pd.testing.assert_series_equal(net["daily_wealth"].loc[:cutoff], changed["daily_wealth"].loc[:cutoff])
    signal_cols = ["signal_date", "exec_date", "w_spy_signal"]
    pd.testing.assert_frame_equal(
        orders.loc[orders["signal_date"] <= cutoff, signal_cols].reset_index(drop=True),
        changed["orders"].loc[changed["orders"]["signal_date"] <= cutoff, signal_cols].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(orders.loc[orders["exec_date"] <= cutoff],
                                  changed["orders"].loc[changed["orders"]["exec_date"] <= cutoff])
    monthly = net["monthly_returns"]
    assert len(monthly) == 216 and len(net["monthly_wealth"]) == 217
    assert net["monthly_wealth"].iloc[0] == 1.0
    assert monthly.index.equals(spy_returns(px).index) and monthly.index.equals(rf_returns(px).index)
    np.testing.assert_allclose((1 + monthly).cumprod(), net["monthly_wealth"].iloc[1:], atol=1e-12)


# ---------- Reporting: display rules and charts shared by the notebook and the Word builder ----------
PALETTE = {
    "navy": "#12326E",      # Nova Deep Cobalt: strategy and headings
    "teal": "#0E7C86",      # single accent: monthly 65/35 and markers
    "grey": "#8A8F98",      # market reference
    "charcoal": "#2E3440",  # text and target line
    "grid": "#E3E6EA",
    "corridor": "#DCEFF0",  # tolerance band
}
SERIES_STYLE = {  # distinguishable in grayscale: solid / dashed / dotted
    STRATEGY: {"color": PALETTE["navy"], "linestyle": "-", "linewidth": 2.0},
    MONTHLY: {"color": PALETTE["teal"], "linestyle": "--", "linewidth": 1.6},
    MARKET: {"color": PALETTE["grey"], "linestyle": ":", "linewidth": 1.9},
}
# Each performance row: display unit and decimals. "n.a." = undefined (zero tracking error);
# "—" = comparison not reported by design.
METRIC_FORMATS = {
    "Annualised mean return": ("percent", 2), "Annualised volatility": ("percent", 2),
    "Annualised Sharpe": ("ratio", 2), "Maximum month-end drawdown": ("percent", 2),
    "CAGR": ("percent", 2), "Annualised alpha vs SPY": ("percent", 2),
    "Beta vs SPY": ("ratio", 2), "Annualised IR vs SPY": ("ratio", 2),
    "Annualised IR vs 65/35 without rules": ("ratio", 2),
    "Annualised tracking error vs 65/35 without rules": ("percent", 2),
}
IMPLEMENTATION_ROWS = ("Annualised IR vs 65/35 without rules", "Annualised tracking error vs 65/35 without rules")


def format_metric(label, value):
    unit, decimals = METRIC_FORMATS[label]
    if pd.isna(value):
        return "n.a."
    return f"{value:.{decimals}%}" if unit == "percent" else f"{value:.{decimals}f}"


def format_performance_table(table):
    """Display copy of performance_table(); rows relative to 65/35 without rules are reported for the strategy only."""
    shown = pd.DataFrame({name: [format_metric(label, table.loc[label, name]) for label in table.index]
                          for name in table.columns}, index=table.index)
    shown.loc[list(IMPLEMENTATION_ROWS), [MONTHLY, MARKET]] = "—"
    return shown



def cost_exhibit(sensitivity):
    """Prospectus exhibit: how much do trading costs change the result? (cost per side varies)."""
    rows = sensitivity[sensitivity["group"] == "Cost per side"].set_index("scenario")
    return pd.DataFrame({
        "band_cagr": rows["cagr"], "monthly_cagr": rows["monthly_cagr"],
        "cagr_gap_pp": 100 * (rows["cagr"] - rows["monthly_cagr"]),
        "band_cost_bp": rows["cost_bp_per_year"], "monthly_cost_bp": rows["monthly_cost_bp_per_year"],
    })


def band_exhibit(sensitivity):
    """Prospectus exhibit: what does a wider band trade off? (band width varies; 0 pp = monthly 60/40)."""
    rows = sensitivity[sensitivity["group"] == "Band"].set_index("scenario")
    return pd.DataFrame({
        "cagr": rows["cagr"], "cagr_gap_pp": 100 * (rows["cagr"] - rows["monthly_cagr"]),
        "rebalances": rows["effective_trades"].astype(int), "turnover": rows["turnover_per_year"],
        "cost_bp": rows["cost_bp_per_year"], "avg_drift_pp": 100 * rows["mean_abs_spy_deviation"],
        "max_drift_pp": 100 * rows["max_abs_spy_deviation"],
    })

def _clean_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(PALETTE["grey"])
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=PALETTE["charcoal"], labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.yaxis.label.set_color(PALETTE["charcoal"])


def _spread(values, min_gap):
    """Shift sorted label positions apart by at least min_gap, keeping their order."""
    order = sorted(values, key=values.get)
    placed = {}
    for name in order:
        y = values[name]
        if placed:
            y = max(y, max(placed.values()) + min_gap)
        placed[name] = y
    return placed


def figure_wealth(px, width_in=6.3):
    """Figure 1: month-end net wealth from 1 at the base date, plus the band-minus-monthly gap."""
    import matplotlib.pyplot as plt
    from matplotlib.dates import YearLocator, DateFormatter
    from matplotlib.transforms import blended_transform_factory

    lines = plot_series(px)
    fig, (ax, gap_ax) = plt.subplots(2, 1, figsize=(width_in, 0.64 * width_in), sharex=True,
                                     gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.12})
    for name in lines:
        ax.plot(lines.index, lines[name], **SERIES_STYLE[name])
    end = lines.index[-1]
    beside = blended_transform_factory(ax.transAxes, ax.transData)  # x in axes units, y in data units
    for name, y in _spread(lines.iloc[-1].to_dict(), min_gap=0.42).items():
        ax.text(1.015, y, f"{name}  {lines[name].iloc[-1]:.2f}", transform=beside, va="center",
                fontsize=8, color=SERIES_STYLE[name]["color"])
    ax.axhline(1, color=PALETTE["grey"], linewidth=0.6)
    ax.set_ylabel("Net wealth (USD, start = 1)", fontsize=8)
    ax.set_ylim(0, lines.max().max() * 1.08)
    _clean_axes(ax)

    gap = lines[STRATEGY] - lines[MONTHLY]
    gap_ax.fill_between(gap.index, 0, gap, color=PALETTE["navy"], alpha=0.18, linewidth=0)
    gap_ax.plot(gap.index, gap, color=PALETTE["navy"], linewidth=1.1)
    gap_ax.axhline(0, color=PALETTE["charcoal"], linewidth=0.7)
    gap_ax.text(1.015, gap.iloc[-1], f"{gap.iloc[-1]:+.3f}",
                transform=blended_transform_factory(gap_ax.transAxes, gap_ax.transData),
                va="center", fontsize=8, color=PALETTE["navy"])
    gap_ax.set_ylabel("Band minus\nmonthly (USD)", fontsize=8)
    _clean_axes(gap_ax)
    gap_ax.xaxis.set_major_locator(YearLocator(2))
    gap_ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    gap_ax.set_xlim(lines.index[0], end)
    fig.subplots_adjust(left=0.1, right=0.78, top=0.97, bottom=0.08)
    return fig


def figure_weight(px, width_in=6.3):
    """Figure 2: month-end SPY weight, target, tolerance corridor, signals and next-session executions."""
    import matplotlib.pyplot as plt
    from matplotlib.dates import YearLocator, DateFormatter

    sim = simulate(px)
    weights, orders = sim["monthly_w_spy"] * 100, sim["orders"]
    target, band = 100 * CONFIG["w_spy"], 100 * CONFIG["band"]
    executed = sim["daily_weights"]["SPY"].reindex(orders["exec_date"]) * 100

    fig, ax = plt.subplots(figsize=(width_in, 0.46 * width_in))
    ax.axhspan(target - band, target + band, color=PALETTE["corridor"], linewidth=0,
               label=f"Corridor {target - band:.0f}%–{target + band:.0f}%")
    ax.axhline(target, color=PALETTE["charcoal"], linewidth=0.9, label=f"Target {target:.0f}%")
    ax.plot(weights.index, weights, color=PALETTE["navy"], linewidth=1.3, label="Month-end weight")
    ax.vlines(orders["exec_date"], orders["w_spy_signal"] * 100, executed, color=PALETTE["teal"], linewidth=0.8)
    ax.scatter(orders["signal_date"], orders["w_spy_signal"] * 100, s=22, facecolors="white",
               edgecolors=PALETTE["teal"], linewidths=1.2, zorder=3, label="Signal (month-end close)")
    ax.scatter(orders["exec_date"], executed, s=16, marker="D", color=PALETTE["teal"], zorder=3,
               label="Execution (next session's close)")
    month = pd.Period(CONFIG["figure_order_month"], freq="M")
    shown = orders.loc[orders["signal_date"].dt.to_period("M") == month].iloc[0]
    side = "below" if shown.w_spy_signal < CONFIG["w_spy"] else "above"
    edge = target - band if side == "below" else target + band
    day = lambda d: f"{d.day} {d:%b %Y}"  # noqa: E731
    ax.annotate(f"{day(shown.signal_date)} close: weight {100 * shown.w_spy_signal:.1f}%, {side} {edge:.0f}%\n"
                f"Order executed at the {day(shown.exec_date)} close, back to {target:.0f}%",
                xy=(shown.signal_date, 100 * shown.w_spy_signal), xytext=(0.655, 0.07), textcoords="axes fraction",
                ha="right", fontsize=7.5, color=PALETTE["charcoal"],
                arrowprops={"arrowstyle": "-", "color": PALETTE["charcoal"], "linewidth": 0.7})
    ax.set_ylabel("SPY weight (% of portfolio)", fontsize=8)
    low = min(weights.min(), target - band) - 2
    high = max(weights.max(), target + band) + 1.5
    ax.set_ylim(low, high)
    ax.xaxis.set_major_locator(YearLocator(2))
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    ax.set_xlim(weights.index[0], weights.index[-1])
    _clean_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=7.5,
              handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.27)
    return fig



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


def monte_carlo_figures(result):
    """Return the wealth fan and final-wealth histogram from one set of draws."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator, StrMethodFormatter

    p05, median, p95 = np.quantile(result.wealth, [.05, .50, .95], axis=0)
    fan = Figure(figsize=(12, 7), layout="constrained")
    hist = Figure(figsize=(12, 7), layout="constrained")
    fan_axes = fan.subplots(2, 3, sharex=True, sharey=True)
    hist_axes = hist.subplots(2, 3, sharex=True, sharey=True)
    years = np.arange(result.wealth.shape[2]) / 12
    final = result.wealth[:, :, -1]
    bins = np.linspace(final.min(), final.max(), 45)
    for i, name in enumerate(result.strategies):
        color = f"C{i}"
        axis = fan_axes.flat[i]
        axis.fill_between(years, p05[i], p95[i], color=color, alpha=.24, label="5th–95th percentile")
        axis.plot(years, median[i], color=color, label="Median")
        axis.axhline(OPENING_WEALTH, color="0.45", linewidth=.8)
        axis.set_title(name.replace(" (ex-post benchmark", "\n(ex-post benchmark"), fontsize=9 if name == SAME_EXPOSURE else None)
        axis.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
        axis = hist_axes.flat[i]
        axis.hist(final[:, i], bins=bins, color=color)
        axis.axvline(OPENING_WEALTH, color="0.45", linewidth=.8)
        axis.set_title(name.replace(" (ex-post benchmark", "\n(ex-post benchmark"), fontsize=9 if name == SAME_EXPOSURE else None)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda dollars, _: f"${dollars / 1_000:,.0f}k"))
    fan_axes.flat[-1].axis("off")
    hist_axes.flat[-1].axis("off")
    handles, labels = fan_axes.flat[0].get_legend_handles_labels()
    fan_axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fan.suptitle("Simulated wealth by strategy")
    fan.supxlabel("Years since investment")
    hist.suptitle("Final wealth by strategy")
    hist.supxlabel("Final wealth (USD)")
    hist.supylabel("Number of paths")
    return fan, hist


def figure_brake_wealth(portfolios, px, width_in=6.3):
    """Figure 1 (brake): month-end net wealth from 1 for the Portfolio, 65/35 without rules and SPY."""
    import matplotlib.pyplot as plt
    from matplotlib.dates import YearLocator, DateFormatter
    from matplotlib.transforms import blended_transform_factory

    lines = pd.DataFrame({BRAKE: portfolios[BRAKE]["monthly_wealth"], MONTHLY: portfolios[MONTHLY]["monthly_wealth"]})
    lines[MARKET] = px.loc[lines.index, "SPY"] / px.loc[lines.index[0], "SPY"]
    style = {BRAKE: SERIES_STYLE[STRATEGY], MONTHLY: SERIES_STYLE[MONTHLY], MARKET: SERIES_STYLE[MARKET]}
    fig, ax = plt.subplots(figsize=(width_in, 0.5 * width_in))
    for name in lines:
        ax.plot(lines.index, lines[name], **style[name])
    beside = blended_transform_factory(ax.transAxes, ax.transData)
    for name, y in _spread(lines.iloc[-1].to_dict(), min_gap=0.42).items():
        label = "The Portfolio" if name == BRAKE else name  # the full name does not fit beside the plot
        ax.text(1.015, y, f"{label}  {lines[name].iloc[-1]:.2f}", transform=beside, va="center",
                fontsize=8, color=style[name]["color"])
    ax.axhline(1, color=PALETTE["grey"], linewidth=0.6)
    ax.set_ylabel("Net wealth (USD, start = 1)", fontsize=8)
    ax.set_ylim(0, lines.max().max() * 1.08)
    ax.xaxis.set_major_locator(YearLocator(2))
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    ax.set_xlim(lines.index[0], lines.index[-1])
    _clean_axes(ax)
    fig.subplots_adjust(left=0.09, right=0.72, top=0.97, bottom=0.1)
    return fig


def figure_brake_weight(brake, width_in=6.3):
    """Figure 2 (brake): month-end SPY weight against the 60% ceiling, with the brake's target and trades."""
    import matplotlib.pyplot as plt
    from matplotlib.dates import YearLocator, DateFormatter

    weights = 100 * brake["monthly_w_spy"]
    signals, orders = brake["signals"], brake["orders"]
    target = 100 * signals["SPY"]
    fig, ax = plt.subplots(figsize=(width_in, 0.46 * width_in))
    ax.fill_between(target.index, target, 100 * INITIAL[0], where=signals["active"], step="post",
                    color=PALETTE["corridor"], linewidth=0, label="Brake on (SPY volatility > 15%)")
    ax.axhline(100 * INITIAL[0], color=PALETTE["charcoal"], linewidth=0.9, label=f"Ceiling {100 * INITIAL[0]:.0f}%")
    ax.step(target.index, target, where="post", color=PALETTE["teal"], linewidth=1.0, linestyle="--",
            label="Brake target")
    ax.plot(weights.index, weights, color=PALETTE["navy"], linewidth=1.3, label="Month-end weight")
    ax.scatter(orders["signal_date"], 100 * orders["w_spy_signal"], s=12, facecolors="white",
               edgecolors=PALETTE["teal"], linewidths=1.0, zorder=3, label="Trade signal")
    ax.set_ylabel("SPY weight (% of portfolio)", fontsize=8)
    ax.set_ylim(0, 100 * INITIAL[0] + 6)
    ax.xaxis.set_major_locator(YearLocator(2))
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    ax.set_xlim(weights.index[0], weights.index[-1])
    _clean_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=7.5,
              handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.27)
    return fig


def figure_mc_fan(result, width_in=6.3):
    """Figure 3: the Portfolio's simulated wealth fan (5–95 and 25–75 percentiles) with the medians of 65/35 without rules and SPY."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    years = np.arange(result.wealth.shape[2]) / 12
    brake = result.wealth[:, result.strategies.index(BRAKE)]
    p05, p25, p50, p75, p95 = np.quantile(brake, [.05, .25, .5, .75, .95], axis=0)
    fig, ax = plt.subplots(figsize=(width_in, 0.5 * width_in))
    ax.fill_between(years, p05, p95, color=PALETTE["navy"], alpha=.12, linewidth=0, label="Portfolio: 5th–95th percentile")
    ax.fill_between(years, p25, p75, color=PALETTE["navy"], alpha=.25, linewidth=0, label="Portfolio: 25th–75th percentile")
    ax.plot(years, p50, color=PALETTE["navy"], linewidth=2, label="Portfolio: median")
    for name, label, style in ((MONTHLY, "65/35 without rules: median", "--"), (MARKET, "SPY: median", ":")):
        median = np.median(result.wealth[:, result.strategies.index(name)], axis=0)
        ax.plot(years, median, color=PALETTE["teal"] if style == "--" else PALETTE["grey"], linestyle=style,
                linewidth=1.5, label=label)
    ax.axhline(OPENING_WEALTH, color=PALETTE["grey"], linewidth=0.6)
    ax.set_xlabel("Years since investment", fontsize=8)
    ax.set_ylabel("Wealth (USD)", fontsize=8)
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.set_xlim(0, years[-1])
    _clean_axes(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.14)
    return fig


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
    """Return the B-versus-D historical and paired simulation comparisons."""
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
    """Full-precision official results. Pass precomputed simulations to reuse notebook runs."""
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
