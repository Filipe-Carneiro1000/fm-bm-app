"""65/35 Volatility Brake Lab: the prospectus backtest and Monte Carlo, interactive. Every calculation comes from engine.py."""

import html
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import engine

SNAPSHOT = Path(__file__).resolve().parent / "data" / "prices_snapshot.csv"
BRAKE, BAND, SAME = engine.BRAKE, engine.STRATEGY, engine.SAME_EXPOSURE
MONTHLY, MARKET = engine.MONTHLY, engine.MARKET
BASE_PP = round(100 * engine.CONFIG["w_spy"])
BUY_HOLD = f"{BASE_PP}/{100 - BASE_PP} buy-and-hold"
STRATEGIES = (BRAKE, BAND)
REFERENCES = (MARKET, MONTHLY, SAME, BUY_HOLD)
REVIEWS = {"Daily": "D", "Monthly": "M", "Quarterly": "Q"}


def names(base_pp):
    """Display names that follow the base stock weight (65/35 by default)."""
    split = f"{base_pp}/{100 - base_pp}"
    return {BRAKE: f"Portfolio ({split} + brake)", BAND: f"Variant A ({split}, no brake)",
            SAME: "Benchmark C: same-exposure mix (ex post)",
            MONTHLY: f"{split} monthly", MARKET: "SPY", BUY_HOLD: BUY_HOLD}


LABEL = names(BASE_PP)  # the official (prospectus) names; the Monte Carlo always uses them
# Fixed selector labels (never built from slider values, so a widget keeps its option across reruns).
CHOICE = {BRAKE: "Portfolio (with brake)", BAND: "Variant A (no brake)", MONTHLY: "Same base, rebalanced monthly",
          SAME: "Benchmark C: same-exposure mix (ex post)", MARKET: "SPY", BUY_HOLD: BUY_HOLD}
FIRST_YEAR, LAST_YEAR = 2008, 2025
PERIODS = (f"{FIRST_YEAR}–{LAST_YEAR}", "2008–2016", "2017–2025")  # quick presets
MC_PATHS = 10_000
RESULT_VERSION = 2  # bump when run_scenario's result gains or changes fields
MC_SHOWN = (300, 1000, 3000)  # paths drawn in the cloud: an indicative sample, never all 10,000
DEFAULTS = {
    "strategy": BRAKE,
    "vol_target_pp": round(100 * engine.CONFIG["vol_target"]),
    "vol_window": engine.CONFIG["vol_window"],
    "threshold_pp": round(100 * engine.CONFIG["band"]),
    "cost_bp": round(10_000 * engine.CONFIG["cost"]),
    "years": (FIRST_YEAR, LAST_YEAR),
    "reference": MARKET,
    "log_scale": False,
    "review": "Monthly",
    "base_pp": round(100 * engine.CONFIG["w_spy"]),
    "mc_years": 10,
    "mc_shown": 1000,
    "live_prices": False,
    "compare": False,
    "b2_strategy": BRAKE,
    "b2_vol_target_pp": 10,
    "b2_vol_window": 21,
    "b2_threshold_pp": 5,
    "b2_review": "Monthly",
    "b2_base_pp": 60,  # scenario 2 starts at the common 60/40, to compare with our 65/35
    "b2_cost_bp": 5,
}
SCENARIO_B = "Scenario 2"
# Same hues as the prospectus figures, lightened so they read on a dark background.
# Deeper, well-separated hues on the dark theme (blue / teal / amber / grey / red / purple / orange).
# Light theme: one accent (Apple blue, the Portfolio) and greys of clearly different lightness for everything
# else; line charts also tell them apart by dash pattern.
COLORS = {BRAKE: "#0071E3", BAND: "#1D1D1F", SAME: "#8E8E93", MONTHLY: "#3A3A3C", MARKET: "#AEAEB2",
          BUY_HOLD: "#636366", SCENARIO_B: "#1D1D1F"}
ACCENT = "0,113,227"
DASHES = {BRAKE: "solid", BAND: "solid", SAME: "dashdot", MONTHLY: "dash", MARKET: "dot", BUY_HOLD: "longdashdot",
          SCENARIO_B: "solid"}
GRID, TEXT, MUTED = "rgba(0,0,0,0.06)", "#1D1D1F", "#86868B"
PLOT_CONFIG = {"scrollZoom": False, "displaylogo": False, "doubleClick": "reset",
               "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toImage"]}


# ---------------------------------------------------------------- calculations
def period_bounds(period):
    """'2008–2016' or (2008, 2016) -> ('2008', '2016')."""
    if isinstance(period, str):
        start, end = period.split("–")
    else:
        start, end = period
    return str(start), str(end)


def run_strategy(px, strategy, vol_target_pp, vol_window, threshold_pp, review, base_pp, cost_bp):
    """One full-history engine run of the Portfolio (brake) or Variant A (plain band)."""
    kwargs = {"band": threshold_pp / 100, "cost": cost_bp / 10_000, "review": REVIEWS.get(review, review)}
    if strategy == BRAKE:
        return engine.simulate_brake(px, vol_target=vol_target_pp / 100, vol_window=vol_window,
                                     base_weight=base_pp / 100, **kwargs)
    return engine.simulate(px, w_spy=base_pp / 100, **kwargs)


def run_scenario(px, strategy=BRAKE, vol_target_pp=DEFAULTS["vol_target_pp"], vol_window=DEFAULTS["vol_window"],
                 threshold_pp=DEFAULTS["threshold_pp"], cost_bp=DEFAULTS["cost_bp"],
                 period=PERIODS[0], reference=MARKET, review=DEFAULTS["review"], base_pp=DEFAULTS["base_pp"],
                 scenario_b=None):
    """Compute full histories first, then report the selected window (positions are inherited).

    Benchmark C always uses the brake's average month-end weights at the chosen brake settings.
    scenario_b: (strategy, vol_target_pp, vol_window, threshold_pp, review, base_pp, cost_bp) or None.
    """
    cost, w = cost_bp / 10_000, base_pp / 100
    brake = run_strategy(px, BRAKE, vol_target_pp, vol_window, threshold_pp, review, base_pp, cost_bp)
    main = brake if strategy == BRAKE else run_strategy(px, BAND, vol_target_pp, vol_window, threshold_pp,
                                                         review, base_pp, cost_bp)
    d_weights = engine.same_exposure_weights(brake)
    histories = {
        strategy: main["monthly_returns"],
        MONTHLY: engine.simulate(px, rule="calendar", cost=cost, w_spy=w)["monthly_returns"],
        SAME: engine.simulate_same_exposure(px, d_weights, cost=cost)["monthly_returns"],
        MARKET: engine.spy_returns(px),
    }
    if reference == BUY_HOLD:
        histories[BUY_HOLD] = engine.simulate(px, rule="buyhold")["monthly_returns"]
    second = None
    if scenario_b is not None:
        second = run_strategy(px, *scenario_b)
        histories[SCENARIO_B] = second["monthly_returns"]
    start, end = period_bounds(period)
    returns = pd.DataFrame(histories).loc[start:end]
    months = main["monthly_wealth"].index
    base = months[months.get_loc(returns.index[0]) - 1]
    last = returns.index[-1]
    wealth = pd.concat([pd.DataFrame(1.0, index=[base], columns=returns.columns), (1 + returns).cumprod()])
    orders = main["orders"]
    orders = orders.loc[orders["exec_date"].gt(base) & orders["exec_date"].le(last)]
    scale = main["daily_wealth"].loc[base]
    daily_wealth = main["daily_wealth"].loc[base:last] / scale
    event_cost = orders.set_index("exec_date")["cost"] / scale
    weights = main["daily_weights"].loc[base:last, "SPY"]
    signals = main.get("signals")
    cash = engine.rf_returns(px).loc[returns.index]
    stats = engine._trading_stats(main, start, end)
    return {
        "strategy": strategy,
        "histories": returns,
        "cash": cash,
        "base": base,
        "stats": stats,
        "cost_bp_per_year": stats["cost_bp_per_year"],
        "returns": returns[strategy],
        "wealth": wealth,
        "orders": orders,
        "order_scale": scale,
        "weights": weights,
        "allocation": main["daily_weights"].loc[base:last].resample("ME").last(),
        "target": None if signals is None else signals["SPY"].loc[base:last],
        "brake_on": None if signals is None else signals["active"].loc[base:last],
        "d_weights": d_weights,
        "base_weight": w,
        "second_trades": None if second is None else engine._trading_stats(second, start, end)["effective_trades"],
        "metrics": engine.metrics(returns[strategy], returns[reference], cash),
        "reference_metrics": engine.metrics(returns[reference], returns[reference], cash),
        "cost": event_cost.sum(),
        "trade_count": int(orders["turnover"].gt(1e-12).sum()),
        "daily": pd.DataFrame({
            "strategy_wealth": daily_wealth,
            "strategy_daily_return": daily_wealth.pct_change(),
            "strategy_monthly_return": returns[strategy].reindex(daily_wealth.index),
            "reference_monthly_return": returns[reference].reindex(daily_wealth.index),
            "reference_month_end_wealth": wealth[reference].reindex(daily_wealth.index),
            "spy_weight": weights,
            "gross_turnover": orders.set_index("exec_date")["turnover"].reindex(daily_wealth.index, fill_value=0),
            "trade_cost": event_cost.reindex(daily_wealth.index, fill_value=0),
        }),
    }


def mc_summary(px, years, paths=MC_PATHS):
    """Official-rule Monte Carlo (seed 2270) reduced to what the page shows.

    "sample" keeps the first MC_SHOWN[-1] of the simulated paths (the same run, so the same seed and block draws):
    paths are independent draws, so the first ones are a fair indicative sample. Tables and bands still use all paths.
    """
    result = engine.monte_carlo(px, paths=paths, seed=engine.MC_SEED, horizon_months=12 * years)
    return {
        "table": result.table(),
        "bands": np.quantile(result.wealth, [.05, .25, .5, .75, .95], axis=0),  # quantile, strategy, month
        "final": result.wealth[:, :, -1],
        # only the two strategies the cloud can show, to keep the cached result small
        "sample": {name: result.wealth[:MC_SHOWN[-1], result.strategies.index(name)].astype(np.float32)
                   for name in STRATEGIES if name in result.strategies},
        "strategies": result.strategies,
    }


def extra_metrics(returns, cash):
    """App-only descriptive statistics (not in the prospectus)."""
    excess = returns - cash
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return {
        "sortino": np.sqrt(12) * excess.mean() / downside if downside > 0 else np.nan,
        "best": returns.max(), "worst": returns.min(), "positive": (returns > 0).mean(),
    }


def drawdowns(wealth):
    return wealth / wealth.cummax() - 1


def annual_returns(returns):
    return (1 + returns).groupby(returns.index.year).prod() - 1


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_prices(live):
    """The notebook's frozen snapshot by default (published numbers); live Yahoo prices on request."""
    if live:
        try:
            return engine.download_prices(), "Yahoo Finance"
        except ValueError:
            pass  # fall back to the snapshot below, with a banner
    try:
        return engine.load_snapshot(SNAPSHOT), "Prospectus snapshot"
    except (ValueError, OSError) as exc:
        raise ValueError(f"Could not load adjusted prices: {exc}") from exc


@st.cache_data(max_entries=64, show_spinner=False)
def cached_scenario(_px, source, version, *args, **kwargs):
    """Scenario results per price source and settings; _px is not hashed (it is fixed per source).

    version is part of the cache key: bump RESULT_VERSION whenever run_scenario returns new fields, so a result
    cached by an older version of the app is never reused.
    """
    return run_scenario(_px, *args, **kwargs)


@st.cache_data(max_entries=16, show_spinner=False)
def cached_mc(_px, source, years, sample=MC_SHOWN[-1]):
    # sample is part of the cache key, so a result cached before the path cloud existed is never reused
    return mc_summary(_px, years)


@st.cache_data(max_entries=4, show_spinner=False)
def cached_fingerprint(_px, source):
    return engine.price_panel_metadata(_px)


def performance_table(histories, cash, reference, strategy, label=LABEL):
    """Side-by-side measures. Every number comes from engine.metrics; "—" = not applicable, "n.a." = undefined."""
    columns = list(histories.columns)
    vs_reference = {c: engine.metrics(histories[c], histories[reference], cash) for c in columns}
    vs_monthly = {c: engine.metrics(histories[c], histories[MONTHLY], cash) for c in columns}
    extras = {c: extra_metrics(histories[c], cash) for c in columns}
    ref = label[reference]
    rows = [
        ("Annualised mean return", {c: vs_reference[c]["ann_mean"] for c in columns}, ".2%"),
        ("Annualised volatility", {c: vs_reference[c]["ann_vol"] for c in columns}, ".2%"),
        ("Annualised Sharpe ratio", {c: vs_reference[c]["sharpe"] for c in columns}, ".2f"),
        ("Maximum month-end drawdown", {c: vs_reference[c]["max_dd"] for c in columns}, ".2%"),
        ("CAGR", {c: vs_reference[c]["cagr"] for c in columns}, ".2%"),
        (f"Annualised alpha vs {ref}", {c: vs_reference[c]["alpha"] for c in columns}, ".2%"),
        (f"Beta vs {ref}", {c: vs_reference[c]["beta"] for c in columns}, ".2f"),
    ]
    if reference != MONTHLY:
        rows += [
            (f"Annualised information ratio vs {ref}", {c: vs_reference[c]["ir"] for c in columns}, ".2f"),
            (f"Annualised tracking error vs {ref}", {c: vs_reference[c]["tracking_error"] for c in columns}, ".2%"),
        ]
    rows += [
        (f"Annualised information ratio vs {label[MONTHLY]}",
         {c: vs_monthly[c]["ir"] if c == strategy else None for c in columns}, ".2f"),
        (f"Annualised tracking error vs {label[MONTHLY]}",
         {c: vs_monthly[c]["tracking_error"] if c == strategy else None for c in columns}, ".2%"),
        ("Sortino ratio, annualised (app only)", {c: extras[c]["sortino"] for c in columns}, ".2f"),
        ("Best month (app only)", {c: extras[c]["best"] for c in columns}, ".2%"),
        ("Worst month (app only)", {c: extras[c]["worst"] for c in columns}, ".2%"),
        ("Positive months (app only)", {c: extras[c]["positive"] for c in columns}, ".0%"),
    ]
    table = {"Measure": [label for label, _, _ in rows]}
    for c in columns:
        table[label[c]] = [
            "—" if values[c] is None else "n.a." if pd.isna(values[c]) else format(values[c], fmt)
            for _, values, fmt in rows
        ]
    return pd.DataFrame(table)


# ---------------------------------------------------------------- charts
def styled(fig, x_range, y_range=None, y_title="", height=420, percent=False, log=False):
    """Dark, borderless chart whose zoom cannot leave the data (double-click resets)."""
    fig.update_layout(
        height=height, template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT, "size": 13}, margin={"l": 8, "r": 12, "t": 34, "b": 44}, hovermode="x unified",
        legend={"orientation": "h", "y": 1.1, "x": 0, "bgcolor": "rgba(0,0,0,0)", "itemclick": "toggle",
                "itemdoubleclick": "toggleothers", "font": {"size": 12}},
        hoverlabel={"bgcolor": "rgba(255,255,255,0.96)", "bordercolor": "rgba(0,0,0,0.08)", "font_color": TEXT},
    )
    lo, hi = x_range
    fig.update_xaxes(range=[lo, hi], minallowed=lo, maxallowed=hi, showgrid=False, linecolor=GRID,
                     zeroline=False)
    y = {"gridcolor": GRID, "zeroline": False, "title": y_title}
    if y_range is not None and not log:
        pad = 0.06 * (y_range[1] - y_range[0])
        y.update(range=[y_range[0] - pad, y_range[1] + pad], minallowed=y_range[0] - pad, maxallowed=y_range[1] + pad)
    if percent:
        y["tickformat"] = ".0%"
    if log:
        y["type"] = "log"
    fig.update_yaxes(**y)
    return fig


def wealth_chart(wealth, strategy, reference, log=False, label=LABEL):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.05)
    for col in wealth:
        fig.add_scatter(x=wealth.index, y=wealth[col], name=label[col], mode="lines", row=1, col=1,
                        visible=True if col in (strategy, reference) else "legendonly",
                        line={"color": COLORS[col], "dash": DASHES[col], "width": 3 if col == strategy else 2},
                        hovertemplate="$%{y:.3f}")
    gap = wealth[strategy] - wealth[reference]
    fig.add_scatter(x=gap.index, y=gap, name=f"Strategy minus {label[reference]}", mode="lines", row=2, col=1,
                    fill="tozeroy", line={"color": COLORS[strategy], "width": 1.5},
                    fillcolor="rgba(0,113,227,0.10)", hovertemplate="%{y:+.3f}", showlegend=False)
    styled(fig, (wealth.index[0], wealth.index[-1]), height=520)
    top = wealth.max().max()
    fig.update_yaxes(title="Value of $1", tickprefix="$", row=1, col=1, type="log" if log else "linear",
                     **({} if log else {"range": [0, top * 1.08], "minallowed": 0, "maxallowed": top * 1.08}))
    span = max(abs(gap.min()), abs(gap.max())) * 1.15 or 0.01
    fig.update_yaxes(title="Strategy − reference", tickprefix="$", row=2, col=1,
                     range=[min(gap.min() * 1.15, -0.02 * span), span], minallowed=-span, maxallowed=span)
    fig.add_hline(y=0, line_color=MUTED, line_width=1, row=2, col=1)
    return fig


def drawdown_chart(wealth, strategy, reference, label=LABEL):
    dd = drawdowns(wealth)
    fig = go.Figure()
    for col in dd:
        fig.add_scatter(x=dd.index, y=dd[col], name=label[col], mode="lines",
                        visible=True if col in (strategy, reference) else "legendonly",
                        line={"color": COLORS[col], "dash": DASHES[col], "width": 2.6 if col == strategy else 1.8},
                        hovertemplate="%{y:.1%}")
    return styled(fig, (dd.index[0], dd.index[-1]), (dd.min().min(), 0), "Fall from previous peak", percent=True)


def allocation_chart(result, base):
    """The stock weight at each month-end, and the part the brake moved into T-bills (bonds stay fixed)."""
    alloc = result["allocation"]
    spy = alloc["SPY"]
    fig = go.Figure()
    fig.add_scatter(x=spy.index, y=[base] * len(spy), mode="lines", line={"width": 0}, hoverinfo="skip",
                    showlegend=False)
    if "BIL" in alloc and alloc["BIL"].max() > 1e-9:
        # green only below the normal weight: above it stocks simply grew, nothing moved into T-bills
        fig.add_scatter(x=spy.index, y=spy.clip(upper=base), mode="lines", fill="tonexty", fillcolor="rgba(52,199,89,0.30)",
                        line={"width": 0, "shape": "hv"}, name="Moved to T-bills (BIL)",
                        customdata=alloc["BIL"], hovertemplate="T-bills %{customdata:.0%}<extra></extra>")
    fig.add_scatter(x=spy.index, y=spy, mode="lines", name="Stocks (SPY)",
                    line={"color": f"rgb({ACCENT})", "width": 2.4, "shape": "hv"},
                    hovertemplate="Stocks %{y:.0%}<extra></extra>")
    fig.add_hline(y=base, line_dash="dot", line_color=MUTED, line_width=1,
                  annotation_text=f"Normal stock weight {base:.0%}", annotation_position="top left",
                  annotation_font={"size": 11, "color": MUTED})
    lo, hi = spy.index[0], spy.index[-1]
    for name, start, low in CRASHES:
        a, b = pd.Period(start, "M").end_time.normalize(), pd.Period(low, "M").end_time.normalize()
        if a >= lo and b <= hi:
            fig.add_vrect(x0=a, x1=b, fillcolor="rgba(255,107,94,0.07)", line_width=0, layer="below",
                          annotation_text=name, annotation_position="bottom left",
                          annotation_font={"size": 11, "color": MUTED})
    styled(fig, (lo, hi), (0, max(base, float(spy.max())) + 0.08), "Stocks in the portfolio", height=440,
           percent=True)
    fig.update_layout(hovermode="x unified")
    return fig


def annual_chart(returns, reference, label=LABEL):
    yearly = annual_returns(returns)
    fig = go.Figure()
    for col in yearly:
        main = col in (BRAKE, BAND) and col == yearly.columns[0]  # the selected strategy is the first column
        fig.add_bar(x=yearly.index.astype(str), y=yearly[col], name=label[col], marker_color=COLORS[col],
                    visible=True if main or col == reference else "legendonly",
                    marker_line={"color": "#004A99" if main else "rgba(0,0,0,0)", "width": 1.2 if main else 0},
                    hovertemplate="%{y:.1%}")
    fig.update_layout(barmode="group", bargap=0.25)
    styled(fig, (-0.5, len(yearly) - 0.5), (min(yearly.min().min(), 0), max(yearly.max().max(), 0)),
           "Calendar-year return", percent=True)
    fig.update_xaxes(type="category")
    return fig


def cloud_chart(mc, strategy, shown=MC_SHOWN[1]):
    """Only the simulated wealth paths (an indicative sample): no bands, medians or legend."""
    paths = mc["sample"][strategy][:shown].astype(float)
    years = np.arange(paths.shape[1]) / 12
    # All paths as one WebGL trace separated by gaps: fast even at 3,000 paths.
    xs = np.tile(np.append(years, np.nan), shown)
    ys = np.hstack([paths, np.full((shown, 1), np.nan)]).ravel()
    alpha = {300: 0.12, 1000: 0.055}.get(shown, 0.028)
    fig = go.Figure(go.Scattergl(x=xs, y=ys, mode="lines", connectgaps=False, hoverinfo="skip", showlegend=False,
                                 name=f"{shown:,} of {MC_PATHS:,} simulated paths (indicative sample)",
                                 line={"color": f"rgba({ACCENT},{alpha})", "width": 1}))
    lo, hi = (float(v) for v in np.quantile(paths, [0.002, 0.998]))
    styled(fig, (0, years[-1]), (lo, hi), "Wealth (USD)", height=520)
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(title="Years since investment")
    return fig


def histogram_chart(mc, strategy, reference):
    fig = go.Figure()
    final = mc["final"]
    lo, hi = float(final.min()), float(np.quantile(final, 0.995))
    bins = {"start": lo, "end": hi, "size": (hi - lo) / 70}  # the same bins for every series
    for name in dict.fromkeys(n for n in (strategy, reference) if n in mc["strategies"]):
        fig.add_histogram(x=final[:, mc["strategies"].index(name)], name=LABEL[name], xbins=bins,
                          opacity=0.85 if name == strategy else 0.45, marker_color=COLORS[name],
                          hovertemplate="$%{x:,.0f}: %{y} paths<extra></extra>")
    fig.update_layout(barmode="overlay")
    styled(fig, (final.min(), np.quantile(final, 0.995)), y_title="Number of paths", height=380)
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", title="Final wealth (USD)")
    fig.add_vline(x=engine.OPENING_WEALTH, line_color=MUTED, line_width=1)
    return fig


def trades_table(result):
    orders, scale = result["orders"], result["order_scale"]
    if orders.empty:
        return pd.DataFrame()
    per_10k = 10_000 / scale
    table = pd.DataFrame({
        "Signal (close)": orders["signal_date"].dt.date,
        "Executed (next close)": orders["exec_date"].dt.date,
        "SPY weight at signal (%)": 100 * orders["w_spy_signal"],
        "SPY weight before trade (%)": 100 * orders["w_spy_before_exec"],
    })
    for ticker in ("SPY", "IEF", "BIL"):
        if f"traded_{ticker}" in orders:
            table[f"{ticker} traded ($)"] = orders[f"traded_{ticker}"] * per_10k
    table["Turnover (%)"] = 100 * orders["turnover"]
    table["Cost ($)"] = orders["cost"] * per_10k
    return table


# ---------------------------------------------------------------- page
CSS = """
<style>
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
html, body, [class*="css"], .stMarkdown, button, input {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", system-ui, sans-serif;}
/* backdrop: a quiet off-white with two soft colour fields, so the glass has something to blur */
[data-testid="stAppViewContainer"] {
  background: radial-gradient(1100px 620px at 8% -12%, rgba(0,113,227,.11), transparent 62%),
              radial-gradient(900px 520px at 100% -4%, rgba(175,82,222,.07), transparent 60%),
              radial-gradient(800px 600px at 50% 110%, rgba(52,199,89,.05), transparent 60%), #F5F5F7;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2rem; max-width: 1240px;}

/* glass surfaces: cards, panels, charts and tables */
[class*="st-key-glass"], [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
  background: rgba(255,255,255,.72); -webkit-backdrop-filter: blur(20px) saturate(180%);
  backdrop-filter: blur(20px) saturate(180%); border: 1px solid rgba(255,255,255,.7) !important;
  border-radius: 18px !important; box-shadow: 0 1px 2px rgba(0,0,0,.04), 0 8px 28px rgba(0,0,0,.06);}
[class*="st-key-glass"] {padding: 1.1rem 1.2rem !important;}
[data-testid="stPlotlyChart"] {padding: 14px 12px 16px 12px; box-shadow: 0 1px 2px rgba(0,0,0,.04), 0 14px 40px rgba(0,0,0,.08);}
[data-testid="stDataFrame"] {padding: 6px; overflow: hidden;}

/* type: size-specific tracking, weight for hierarchy */
.page-title {font-size: 2.6rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.08; color: #1D1D1F;
             margin: 1.1rem 0 .4rem 0;}
.section-title {font-size: 1.4rem; font-weight: 650; letter-spacing: -0.015em; color: #1D1D1F; margin: .6rem 0 1rem 0;}
.brand {font-weight: 700; font-size: 1.2rem; letter-spacing: -0.01em; color: #1D1D1F; line-height: 1.2;
        padding-top: .2rem; margin-bottom: 1.1rem;}
.brand span {display: block; font-weight: 400; font-size: .82rem; color: #6E6E73; letter-spacing: .01em; margin-top: .3rem;}
[data-testid="stMetricValue"] {font-size: 2.1rem; font-weight: 600; letter-spacing: -0.02em; color: #1D1D1F;}
[data-testid="stMetricLabel"] p {color: #6E6E73; font-size: .8rem; letter-spacing: .01em;}
.settings-line {color: #6E6E73; font-size: .9rem; padding-top: .45rem;}
.settings-line strong {color: #1D1D1F; font-weight: 600;}
.note {color: #6E6E73; font-size: .85rem; margin: .5rem 0 1.6rem .2rem;}
.note strong {color: #1D1D1F; font-weight: 600;}
.hint {cursor: help; color: #AEAEB2; margin-left: .3rem;}
.hint:hover {color: #1D1D1F;}
hr {border-color: rgba(0,0,0,.06) !important; margin: 1.6rem 0 !important;}

/* buttons: light material, instant press feedback; the primary action is the blue pill */
.stButton button, .stDownloadButton button {border-radius: 12px; border: 1px solid rgba(0,0,0,.08);
  background: rgba(255,255,255,.85); color: #1D1D1F; box-shadow: 0 1px 2px rgba(0,0,0,.05);
  transition: transform 100ms ease-out, box-shadow 150ms ease-out, background 150ms ease-out;}
.stButton button:hover, .stDownloadButton button:hover {background: #FFFFFF; border-color: rgba(0,0,0,.12);
  box-shadow: 0 2px 10px rgba(0,0,0,.08);}
.stButton button:active, .stDownloadButton button:active {transform: scale(0.97);}
.stButton button[kind="primary"] {background: #0071E3; color: #FFFFFF; border: none; border-radius: 980px;
  box-shadow: 0 6px 18px rgba(0,113,227,.28); font-weight: 600;}
.stButton button[kind="primary"]:hover {background: #0077ED;}

/* cover */
.cover {display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
        gap: .8rem; padding: 6vh 0 1.6rem 0;}
.cover .kicker {color: #6E6E73; letter-spacing: .16em; font-size: .78rem; text-transform: uppercase;}
.cover .title {font-size: clamp(2.8rem, 6.5vw, 4.6rem); font-weight: 700; letter-spacing: -0.035em; line-height: 1.04;
               color: #1D1D1F;}
.cover .lede {color: #6E6E73; font-size: 1.18rem; line-height: 1.5; max-width: 620px; margin: 0;}
.cover .facts {display: flex; gap: 2.4rem; flex-wrap: wrap; justify-content: center; margin-top: .9rem;}
.cover .facts div {color: #6E6E73; font-size: .85rem;}
.cover .facts b {display: block; color: #1D1D1F; font-size: 1.4rem; font-weight: 650; letter-spacing: -0.01em;}
.cover svg {width: min(420px, 70vw); height: auto; margin-top: .6rem;}
.cover .line {fill: none; stroke: #0071E3; stroke-width: 3; stroke-linecap: round;}
.cover .line2 {fill: none; stroke: #AEAEB2; stroke-width: 2; stroke-dasharray: 4 6; stroke-linecap: round;}

/* skeleton loading screen: the page's shape in soft blocks, with a slow shimmer */
.skeleton {display: flex; flex-direction: column; gap: 1.1rem; padding-top: .4rem;}
.sk {border-radius: 10px; background: linear-gradient(90deg, #E8E8ED 25%, #F2F2F5 37%, #E8E8ED 63%);
     background-size: 400% 100%; animation: shimmer 1.5s ease-in-out infinite;}
.sk-title {width: 260px; height: 2.4rem;}
.sk-sub {width: 520px; max-width: 80%; height: .9rem;}
.sk-glass {background: rgba(255,255,255,.72); -webkit-backdrop-filter: blur(20px) saturate(180%);
  backdrop-filter: blur(20px) saturate(180%); border: 1px solid rgba(255,255,255,.7); border-radius: 18px;
  box-shadow: 0 1px 2px rgba(0,0,0,.04), 0 8px 28px rgba(0,0,0,.06); padding: 1.1rem 1.2rem;}
.sk-row {display: grid; grid-template-columns: repeat(5, 1fr); gap: 1.2rem;}
.sk-label {height: .7rem; width: 60%; margin-bottom: .6rem;}
.sk-value {height: 1.9rem; width: 75%;}
.sk-chart svg {width: 100%; height: 170px; display: block;}
.sk-chart .grid line {stroke: rgba(0,0,0,.05); stroke-width: 1;}
.sk-trace {fill: none; stroke: #0071E3; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round;
           vector-effect: non-scaling-stroke;}
.sk-chart .trace {fill: none; stroke: #0071E3; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round;
                  stroke-dasharray: 900; stroke-dashoffset: 900; animation: draw 2.4s ease-in-out infinite;}
.sk-grid {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.2rem;}
.sk-line {height: .8rem; width: 85%; margin-bottom: .55rem;}
.sk-line.short {width: 55%;}
.sk-msg {color: #6E6E73; font-size: .9rem; margin: .2rem 0 0 .2rem;}
@keyframes shimmer {0% {background-position: 100% 0;} 100% {background-position: 0 0;}}
@keyframes draw {0% {stroke-dashoffset: 900;} 60% {stroke-dashoffset: 0;} 85% {stroke-dashoffset: 0; opacity: 1;}
                 100% {stroke-dashoffset: 0; opacity: 0;}}

/* bento home */
.hero {padding: 3.2rem 0 2.2rem 0;}
.hero-k {color: #0071E3; font-weight: 600; font-size: .95rem; letter-spacing: .01em;}
.hero-t {font-size: clamp(2.8rem, 6vw, 4.4rem); font-weight: 700; letter-spacing: -0.035em; line-height: 1.04;
         color: #1D1D1F; margin: .3rem 0 .8rem 0;}
.hero-s {font-size: 1.2rem; line-height: 1.5; color: #6E6E73; max-width: 660px;}
.hero-s b {color: #1D1D1F; font-weight: 600;}
[class*="st-key-glass_tile_"] {position: relative; min-height: 236px; cursor: pointer; overflow: hidden;
  padding: 1.35rem 1.45rem 1.45rem 1.45rem !important; margin-bottom: .35rem;
  transition: transform 260ms cubic-bezier(.2,.8,.2,1), box-shadow 260ms cubic-bezier(.2,.8,.2,1);}
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-glass_tile_"]) {flex: 1 1 auto;}
[data-testid="stLayoutWrapper"] > [class*="st-key-glass_tile_"] {flex: 1 1 auto;}
[class*="st-key-glass_tile_"]:hover {transform: translateY(-3px);
  box-shadow: 0 2px 4px rgba(0,0,0,.04), 0 22px 48px rgba(0,0,0,.11);}
[class*="st-key-glass_tile_"]:active {transform: scale(.985); transition-duration: 90ms;}
[class*="st-key-glass_tile_"]:has(button:focus-visible) {outline: 3px solid rgba(0,113,227,.45); outline-offset: 3px;}
[class*="st-key-glass_tile_"] [data-testid="stElementContainer"]:has(.stButton) {position: absolute; inset: 0;
  z-index: 3; margin: 0 !important; width: 100% !important;}
[class*="st-key-glass_tile_"] .stButton, [class*="st-key-glass_tile_"] .stButton button {width: 100%; height: 100%;}
[class*="st-key-glass_tile_"] .stButton button {opacity: 0; cursor: pointer;}
.tile-k {display: flex; justify-content: space-between; color: #6E6E73; font-size: .86rem; font-weight: 500;}
.tile-go {color: #AEAEB2; font-size: 1.3rem; line-height: .8; transition: transform 260ms cubic-bezier(.2,.8,.2,1);}
[class*="st-key-glass_tile_"]:hover .tile-go {transform: translateX(3px); color: #0071E3;}
.tile-v {font-size: 2.3rem; font-weight: 650; letter-spacing: -0.03em; line-height: 1.1; color: #1D1D1F; margin-top: .55rem;}
[class*="_wide"] .tile-v {font-size: 2.8rem;}
.tile-s {color: #6E6E73; font-size: .9rem; margin-top: .3rem;}
.spark {width: 100%; height: 84px; display: block; margin-top: .9rem;}
[class*="_wide"] .spark {height: 110px;}
.hbars {margin-top: 1.1rem; display: grid; gap: .55rem;}
.hb {display: grid; grid-template-columns: 7.5rem 1fr 2.6rem; align-items: center; gap: .6rem; font-size: .82rem; color: #6E6E73;}
.hb i {height: 8px; border-radius: 980px; display: block;}
.hb b {color: #1D1D1F; font-weight: 600; text-align: right;}
.steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem; margin-top: 1.4rem; position: relative;}
.steps:before {content: ""; position: absolute; left: 6px; right: 30%; top: 5px; height: 2px; background: rgba(0,113,227,.25);}
.st {position: relative; font-size: .8rem; color: #6E6E73;}
.st i {display: block; width: 12px; height: 12px; border-radius: 50%; background: #0071E3; box-shadow: 0 0 0 4px rgba(0,113,227,.15);
       margin-bottom: .55rem;}
.st b {display: block; color: #1D1D1F; font-weight: 600; font-size: .86rem;}
.chips {display: flex; flex-wrap: wrap; gap: .4rem; margin-top: 1rem; padding-bottom: .2rem;}
.chip {background: rgba(0,0,0,.045); color: #1D1D1F; border-radius: 980px; padding: .24rem .68rem; font-size: .78rem;}
.crashes {display: grid; gap: .5rem; margin-top: 1rem;}
.cr {display: grid; grid-template-columns: 8.5rem 1fr 2.6rem 2.6rem; align-items: center; gap: .6rem; font-size: .8rem; color: #6E6E73;}
.crb {display: grid; gap: 3px;}
.crb i {height: 7px; border-radius: 980px; display: block;}
.cr b {color: #0071E3; font-weight: 650; text-align: right;}
.cr em {font-style: normal; color: #FF6B5E; text-align: right;}
.mc-wait {position: fixed; inset: 0; z-index: 1000; display: flex; align-items: center; justify-content: center;
  background: rgba(245,245,247,.55); -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
  animation: fadein 220ms ease-out both;}
.mc-card {background: rgba(255,255,255,.82); border: 1px solid rgba(255,255,255,.8); border-radius: 22px;
  box-shadow: 0 2px 4px rgba(0,0,0,.04), 0 24px 60px rgba(0,0,0,.12); padding: 1.6rem 2.2rem 1.4rem; text-align: center;
  animation: rise 320ms cubic-bezier(.2,.8,.2,1) both;}
.mc-card svg {width: 260px; height: 140px; display: block; margin: 0 auto .8rem;}
.mcp {fill: none; stroke: rgba(0,113,227,.35); stroke-width: 1.6; stroke-linecap: round; stroke-dasharray: 320;
      stroke-dashoffset: 320; animation: draw2 1.8s ease-in-out infinite;}
.mcm {fill: none; stroke: #0071E3; stroke-width: 3; stroke-linecap: round; stroke-dasharray: 320; stroke-dashoffset: 320;
      animation: draw2 1.8s ease-in-out infinite .45s;}
.mc-t {font-size: 1.15rem; font-weight: 650; letter-spacing: -0.01em; color: #1D1D1F;}
.mc-s {font-size: .88rem; color: #6E6E73; margin-top: .2rem;}
@keyframes draw2 {0% {stroke-dashoffset: 320;} 60% {stroke-dashoffset: 0;} 90% {stroke-dashoffset: 0; opacity: 1;}
                  100% {stroke-dashoffset: 0; opacity: 0;}}
@keyframes fadein {from {opacity: 0;} to {opacity: 1;}}
@keyframes rise {from {opacity: 0; transform: translateY(8px) scale(.98);} to {opacity: 1; transform: none;}}
@media (prefers-reduced-motion: reduce) {
  .mcp, .mcm {animation: none; stroke-dashoffset: 0;}
  .mc-wait, .mc-card {animation: none;}
  [class*="st-key-glass_tile_"], .tile-go {transition: none;}
  [class*="st-key-glass_tile_"]:hover, [class*="st-key-glass_tile_"]:active {transform: none;}
  [class*="st-key-glass_tile_"]:hover .tile-go {transform: none;}
  .sk {animation: none;}
  .sk-chart .trace {animation: none; stroke-dashoffset: 0;}
  .stButton button, .stDownloadButton button {transition: none;}
  .stButton button:active, .stDownloadButton button:active {transform: none;}
}
@media (prefers-reduced-transparency: reduce) {
  [class*="st-key-glass"], [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], .sk-glass {
    background: #FFFFFF; backdrop-filter: none; -webkit-backdrop-filter: none;}
}
</style>
"""
COVER = """
<div class="cover">
  <div class="kicker">Nova SBE · 2270 Financial Modeling · Investor prospectus app</div>
  <div class="title">The Portfolio</div>
  <p class="lede">A 65/35 portfolio of US stocks and Treasuries with a volatility brake: when markets turn wild,
  part of the stock weight moves to T-bills, and it comes back when they calm down.</p>
  <svg viewBox="0 0 420 90" aria-hidden="true">
    <path class="line2" d="M0 70 L40 62 L80 74 L120 50 L160 58 L200 30 L240 66 L280 24 L320 40 L360 12 L420 18"/>
    <path class="line" d="M0 72 L40 66 L80 68 L120 56 L160 58 L200 44 L240 52 L280 36 L320 38 L360 26 L420 22"/>
  </svg>
  <div class="facts"><div><b>2008–2025</b>backtest on real data</div><div><b>10,000</b>simulated futures</div>
  <div><b>5 bp</b>cost per side, no look-ahead</div></div>
</div>
"""
MC_LOADER = """
<div class="mc-wait" role="status" aria-label="Running the Monte Carlo simulation">
  <div class="mc-card">
    <svg viewBox="0 0 260 140" aria-hidden="true"><path class='mcp' style='animation-delay:0.00s' d='M10 120 C 90 126, 170 134, 250 140'/><path class='mcp' style='animation-delay:0.07s' d='M10 120 C 90 122, 170 126, 250 128'/><path class='mcp' style='animation-delay:0.14s' d='M10 120 C 90 119, 170 117, 250 116'/><path class='mcp' style='animation-delay:0.21s' d='M10 120 C 90 116, 170 110, 250 106'/><path class='mcp' style='animation-delay:0.28s' d='M10 120 C 90 113, 170 103, 250 96'/><path class='mcp' style='animation-delay:0.35s' d='M10 120 C 90 110, 170 96, 250 86'/><path class='mcp' style='animation-delay:0.42s' d='M10 120 C 90 107, 170 89, 250 76'/><path class='mcp' style='animation-delay:0.49s' d='M10 120 C 90 104, 170 82, 250 66'/><path class='mcp' style='animation-delay:0.56s' d='M10 120 C 90 100, 170 74, 250 54'/><path class='mcp' style='animation-delay:0.63s' d='M10 120 C 90 96, 170 64, 250 40'/><path class='mcp' style='animation-delay:0.70s' d='M10 120 C 90 91, 170 53, 250 24'/><path class="mcm" d="M10 120 C 90 110, 170 92, 250 74"/></svg>
    <div class="mc-t">Simulating 10,000 futures</div>
    <div class="mc-s">over {years} years · a few seconds</div>
  </div>
</div>
"""
SPLASH = """
<div class="skeleton" role="status" aria-label="Loading">
  <div class="sk sk-title"></div>
  <div class="sk sk-sub"></div>
  <div class="sk-glass"><div class="sk-row"><div><div class='sk sk-label'></div><div class='sk sk-value'></div></div><div><div class='sk sk-label'></div><div class='sk sk-value'></div></div><div><div class='sk sk-label'></div><div class='sk sk-value'></div></div><div><div class='sk sk-label'></div><div class='sk sk-value'></div></div><div><div class='sk sk-label'></div><div class='sk sk-value'></div></div></div></div>
  <div class="sk-glass sk-chart">
    <svg viewBox="0 0 560 170" preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <clipPath id="sk-reveal"><rect x="0" y="0" width="0" height="170">
          <animate attributeName="width" values="0;560" dur="2.2s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1"/></rect></clipPath>
        <linearGradient id="sk-fade" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="#0071E3" stop-opacity=".18"/><stop offset="1" stop-color="#0071E3" stop-opacity="0"/>
        </linearGradient>
      </defs>
      <g class="grid"><line x1="0" y1="40" x2="560" y2="40"/><line x1="0" y1="85" x2="560" y2="85"/>
        <line x1="0" y1="130" x2="560" y2="130"/></g>
      <g clip-path="url(#sk-reveal)">
        <path d="M5 150 L60 156 L105 148 L150 138 L200 131 L250 120 L300 114 L350 94 L390 103 L430 79 L470 81 L520 58 L555 46 L555 170 L5 170 Z" fill="url(#sk-fade)"/>
        <path class="sk-trace" d="M5 150 L60 156 L105 148 L150 138 L200 131 L250 120 L300 114 L350 94 L390 103 L430 79 L470 81 L520 58 L555 46"/>
      </g>
      <circle r="5" fill="#0071E3"><animateMotion dur="2.2s" repeatCount="indefinite" path="M5 150 L60 156 L105 148 L150 138 L200 131 L250 120 L300 114 L350 94 L390 103 L430 79 L470 81 L520 58 L555 46" keyPoints="0;1" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1"/></circle>
    </svg>
  </div>
  <div class="sk-grid"><div class='sk-glass'><div class='sk sk-line'></div><div class='sk sk-line short'></div></div><div class='sk-glass'><div class='sk sk-line'></div><div class='sk sk-line short'></div></div><div class='sk-glass'><div class='sk sk-line'></div><div class='sk sk-line short'></div></div><div class='sk-glass'><div class='sk sk-line'></div><div class='sk sk-line short'></div></div><div class='sk-glass'><div class='sk sk-line'></div><div class='sk sk-line short'></div></div><div class='sk-glass'><div class='sk sk-line'></div><div class='sk sk-line short'></div></div></div>
  <p class="sk-msg">Rebuilding 18 years of the 65/35 volatility brake…</p>
</div>
"""


def compare_tab(result, label, state):
    compare = state["compare"]
    # one period for both scenarios (same keys as on Setup, so the two pages stay in step)
    p1, p2, _ = st.columns([2, 1.2, 1.8])
    p1.slider("Period (both scenarios)", FIRST_YEAR, LAST_YEAR, key="years",
              help="Both scenarios start at $1 at the start of the first year and run to the end of the last.")
    p2.selectbox("Quick period", PERIODS, key="preset", index=None, placeholder="Choose a preset",
                 on_change=apply_preset)
    st.toggle("Add a second scenario", key="compare")
    if not compare:
        note("Switch it on to race a second set of settings against the main one, for example daily review "
             "and a 70% base.")
        return
    b = st.columns([1.4, 1, 0.9, 1, 1.3, 1, 1])
    b[0].radio("Scenario 2 strategy", STRATEGIES, key="b2_strategy", horizontal=True, format_func=CHOICE.get)
    b[1].slider("Volatility target (%)", 10, 20, key="b2_vol_target_pp")
    b[2].radio("Window (days)", (21, 63), key="b2_vol_window", horizontal=True)
    b[3].slider("Trade threshold (pp)", 0, 10, key="b2_threshold_pp")
    b[4].radio("Review", tuple(REVIEWS), key="b2_review", horizontal=True)
    b[5].slider("Base stock weight (%)", 40, 80, step=5, key="b2_base_pp")
    b[6].slider("Cost per side (bp)", 0, 25, key="b2_cost_bp")
    if SCENARIO_B not in result["wealth"]:
        return
    strategy = result["strategy"]
    both = result["wealth"][[strategy, SCENARIO_B]]
    names_ab = {strategy: f"Main: {label[strategy]}", SCENARIO_B: f"Scenario 2: {names(state['b2_base_pp'])[state['b2_strategy']]}"}
    fig = go.Figure()
    for col in both:
        fig.add_scatter(x=both.index, y=both[col], name=names_ab[col], mode="lines",
                        line={"color": COLORS[col], "dash": DASHES[col], "width": 2.6}, hovertemplate="$%{y:.3f}")
    styled(fig, (both.index[0], both.index[-1]), (0, both.max().max()), "Value of $1")
    fig.update_yaxes(tickprefix="$")
    st.plotly_chart(fig, key="compare_chart", config=PLOT_CONFIG, use_container_width=True)
    cash, histories = result["cash"], result["histories"]
    setups = {
        strategy: (state["vol_target_pp"], state["vol_window"], state["threshold_pp"], state["review"],
                   state["base_pp"], state["cost_bp"], result["trade_count"]),
        SCENARIO_B: (state["b2_vol_target_pp"], state["b2_vol_window"], state["b2_threshold_pp"], state["b2_review"],
                     state["b2_base_pp"], state["b2_cost_bp"], result["second_trades"]),
    }
    rows = {}
    for col, (vol, window, threshold, review, base_pp, cost, trades) in setups.items():
        mm = engine.metrics(histories[col], histories[MARKET], cash)
        rows[names_ab[col]] = {
            "Settings": f"{vol}% vol · {window} d · {threshold} pp · {review} · base {base_pp}% · {cost} bp",
            "Final value of $1": f"${both[col].iloc[-1]:.2f}", "CAGR": f"{mm['cagr']:.2%}",
            "Volatility": f"{mm['ann_vol']:.2%}", "Sharpe": f"{mm['sharpe']:.2f}",
            "Max month-end drawdown": f"{mm['max_dd']:.2%}", "Beta vs SPY": f"{mm['beta']:.2f}", "Trades": f"{trades:,}",
        }
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.caption(f"Same period ({state['years'][0]}–{state['years'][1]}) and prices for both. Volatility settings apply to the brake only.")


def reset_controls():
    st.session_state.update(DEFAULTS)


def apply_preset():
    preset = st.session_state["preset"] or PERIODS[0]  # clearing the preset (x) goes back to the full period
    st.session_state["years"] = tuple(int(y) for y in period_bounds(preset))


def controls():
    is_brake = st.session_state["strategy"] == BRAKE
    label = names(st.session_state["base_pp"])
    with st.container(border=True, key="glass_setup"):
        st.markdown("**Scenario** · change any assumption and every chart and table updates")
        c1, c2, c3, c4, c5 = st.columns([1.4, 1, 0.9, 1, 1.3])
        c1.radio("Strategy", STRATEGIES, key="strategy", horizontal=True, format_func=CHOICE.get,
                 help="The Portfolio is the prospectus strategy. Variant A is the plain band without the brake, for comparison.")
        c2.slider("Volatility target (%)", 10, 20, key="vol_target_pp", disabled=not is_brake,
                  help="SPY weight = base × min(1, target / SPY volatility). The prospectus uses 15%.")
        c3.radio("Volatility window (days)", (21, 63), key="vol_window", horizontal=True, disabled=not is_brake,
                 help="Trading days of SPY returns, up to the review close, used to measure volatility.")
        c4.slider("Trade threshold (pp)", 0, 10, key="threshold_pp",
                  help="Trade when the SPY weight is this far from target (Portfolio: or the target moved this much).")
        c5.radio("Review frequency", tuple(REVIEWS), key="review", horizontal=True,
                 help="How often volatility is measured and the threshold checked (at that close). "
                      "Orders always execute at the next session's close.")
        d1, d2, d3, d4, d5, d6 = st.columns([1, 1, 1.4, 1, 1.2, 0.6])
        d1.slider("Base stock weight (%)", 40, 80, step=5, key="base_pp",
                  help="SPY weight when the brake is off; IEF = 100% − base (0% while the bond switch is on); BIL holds the rest.")
        d2.slider("Trading cost per side (bp)", 0, 25, key="cost_bp",
                  help="Charged on every dollar bought and every dollar sold.")
        d3.slider("Evaluation period", FIRST_YEAR, LAST_YEAR, key="years",
                  help="Positions are inherited from the full backtest; each chart restarts at $1.")
        d4.selectbox("Quick period", PERIODS, key="preset", index=None, placeholder="Choose a preset",
                     on_change=apply_preset)
        d5.selectbox("Benchmark", REFERENCES, key="reference", format_func=CHOICE.get,
                     help="Alpha, beta, information ratio and the lower panel of the growth chart use it.")
        d6.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        d6.button("Reset", on_click=reset_controls, key="reset", help="Back to the prospectus settings",
                  use_container_width=True)


PAGES = ("Home", "Setup", "Growth", "Risk", "Allocation", "Annual returns", "Performance",
         "Compare", "Monte Carlo", "Method")
def note(short, detail=""):
    """One short line under a chart; the full explanation sits in an ⓘ tooltip instead of a paragraph."""
    hint = f" <span class='hint' title='{html.escape(detail, quote=True)}'>ⓘ</span>" if detail else ""
    st.markdown(f"<div class='note'>{short}{hint}</div>", unsafe_allow_html=True)


def go_to(page):
    st.session_state["nav"] = page


def enter_app():
    st.session_state["entered"] = True
    st.session_state["nav"] = "Home"


def cover():
    with st.container():  # one block, so the loading screen replaces the whole cover after Enter
        st.markdown(COVER, unsafe_allow_html=True)
        _, mid, _ = st.columns([2, 1, 2])
        mid.button("Enter", key="enter", on_click=enter_app, type="primary", use_container_width=True)


def settings_line(state, label):
    years = tuple(state["years"])
    brake = (f" · volatility target {state['vol_target_pp']}% · {state['vol_window']}-day window"
             if state["strategy"] == BRAKE else "")
    return (f"<strong>{label[state['strategy']]}</strong>{brake} · threshold {state['threshold_pp']} pp · "
            f"{state['review'].lower()} review · {state['cost_bp']} bp per side · {years[0]}–{years[1]} · "
            f"benchmark {CHOICE[state['reference']]}")


def _points(y, lo, hi, w=300, h=84, pad=6):
    """SVG polyline points for a series scaled into a w x h box (y grows downwards)."""
    y = np.asarray(y, dtype=float)
    x = np.linspace(0, w, len(y))
    span = (hi - lo) or 1.0
    return " ".join(f"{a:.1f},{pad + (h - 2 * pad) * (1 - (b - lo) / span):.1f}" for a, b in zip(x, y))


def spark(series, styles, h=84, fill=False):
    """A tiny chart as inline SVG: series is a list of arrays, styles a list of (colour, width, dash, opacity)."""
    lo = min(float(np.nanmin(v)) for v in series)
    hi = max(float(np.nanmax(v)) for v in series)
    parts = []
    for i, (v, (colour, width, dash, alpha)) in enumerate(zip(series, styles)):
        pts = _points(v, lo, hi, h=h)
        if fill and i == 0:
            parts.append(f"<polygon points='0,{h} {pts} 300,{h}' fill='{colour}' opacity='0.08'/>")
        parts.append(f"<polyline points='{pts}' fill='none' stroke='{colour}' stroke-width='{width}' "
                     f"stroke-dasharray='{dash}' opacity='{alpha}' stroke-linejoin='round' stroke-linecap='round' "
                     "vector-effect='non-scaling-stroke'/>")
    return (f"<svg class='spark' viewBox='0 0 300 {h}' preserveAspectRatio='none' aria-hidden='true'>"
            + "".join(parts) + "</svg>")


def bars(values, h=84):
    """Calendar-year returns as a tiny bar chart around a zero line."""
    v = np.asarray(values, dtype=float)
    top, bottom = max(v.max(), 0), min(v.min(), 0)
    span = (top - bottom) or 1.0
    zero = 6 + (h - 12) * top / span
    step = 300 / len(v)
    rects = []
    for i, r in enumerate(v):
        y1 = 6 + (h - 12) * (top - max(r, 0)) / span
        hgt = (h - 12) * abs(r) / span
        colour = "#0071E3" if r >= 0 else "#AEAEB2"
        rects.append(f"<rect x='{i * step + step * 0.18:.1f}' y='{y1:.1f}' width='{step * 0.64:.1f}' "
                     f"height='{max(hgt, 1):.1f}' rx='1.5' fill='{colour}'/>")
    return (f"<svg class='spark' viewBox='0 0 300 {h}' preserveAspectRatio='none' aria-hidden='true'>"
            f"<line x1='0' y1='{zero:.1f}' x2='300' y2='{zero:.1f}' stroke='rgba(0,0,0,.12)' stroke-width='1' "
            "vector-effect='non-scaling-stroke'/>" + "".join(rects) + "</svg>")


def tile(col, page, kicker, value, sub, art="", wide=False, name=None):
    """One bento tile: the whole tile is the button (an invisible button covers it)."""
    slug = (name or page).lower().replace(" ", "_")
    with col.container(key=f"glass_tile_{slug}{'_wide' if wide else ''}"):
        st.markdown(f"<div class='tile'><div class='tile-k'>{kicker}<span class='tile-go'>›</span></div>"
                    f"<div class='tile-v'>{value}</div><div class='tile-s'>{sub}</div>{art}</div>",
                    unsafe_allow_html=True)
        st.button(f"Open {page}", key=f"open_{name or page}", on_click=go_to, args=(page,))


def home_page(state, label, result, mc, strategy, reference):
    wealth = result["wealth"].drop(columns=SCENARIO_B, errors="ignore")
    m = result["metrics"]
    final, ref_final = wealth[strategy].iloc[-1], wealth[reference].iloc[-1]
    years = tuple(state["years"])
    dd = drawdowns(wealth)
    yearly = annual_returns(result["histories"][[strategy, reference]])
    beat = int((yearly[strategy] > yearly[reference]).sum())
    calm = 1 - float(mc["table"].loc[strategy, "p_drawdown_gt_20pct"])
    weights = result["weights"].resample("ME").last()
    cloud = mc["sample"][strategy][:36]
    blue, grey = "#0071E3", "#AEAEB2"

    st.markdown(f"<div class='hero'><div class='hero-k'>The Portfolio</div>"
                f"<div class='hero-t'>Strategy overview</div>"
                f"<div class='hero-s'>A 65/35 portfolio with a volatility brake and a bond switch. $1 became "
                f"<b>${final:.2f}</b> from {years[0]} to {years[1]}, and its worst fall was "
                f"<b>{m['max_dd']:.1%}</b>.</div></div>", unsafe_allow_html=True)

    r1 = st.columns([2, 1])
    tile(r1[0], "Growth", "Growth of $1", f"${final:.2f}",
         f"{label[strategy]} · {label[reference]} ${ref_final:.2f}",
         spark([wealth[strategy].to_numpy(), wealth[reference].to_numpy()],
               [(blue, 2.4, "", 1), (grey, 1.6, "4 4", 1)], h=110, fill=True), wide=True)
    tile(r1[1], "Risk", "Worst fall", f"−{m['max_dd']:.1%}",
         f"{label[reference]}: −{-dd[reference].min():.1%}",
         spark([dd[strategy].to_numpy(), dd[reference].to_numpy()], [(blue, 2.2, "", 1), (grey, 1.4, "", 1)], h=110))

    r2 = st.columns(3)
    tile(r2[0], "Monte Carlo", "10,000 futures", f"{calm:.0%}",
         "never fall more than 20%",
         spark(list(cloud), [(blue, 1, "", 0.22)] * len(cloud)))
    tile(r2[1], "Allocation", "Stock weight", f"{result['trade_count']:,} trades",
         f"the brake cut stocks when markets got wild" if strategy == BRAKE else "back to target when it drifts",
         spark([weights.to_numpy()], [(blue, 1.8, "", 1)], fill=True))
    tile(r2[2], "Annual returns", "Calendar years", f"{beat} of {len(yearly)}",
         f"years ahead of {label[reference]}", bars(yearly[strategy].to_numpy()))

    crashes = crash_returns(wealth, strategy)
    wins = int((crashes["strategy"] > crashes["spy"]).sum())
    low = min(crashes["spy"].min(), crashes["strategy"].min()) if not crashes.empty else -1
    pairs = "".join(
        f"<div class='cr'><span>{r.crash}</span><div class='crb'>"
        f"<i style='width:{r.spy / low * 100:.0f}%;background:#FF6B5E'></i>"
        f"<i style='width:{r.strategy / low * 100:.0f}%;background:{blue}'></i></div>"
        f"<b>{r.strategy:.0%}</b><em>{r.spy:.0%}</em></div>" for r in crashes.itertuples())
    r3 = st.columns([2, 1])
    tile(r3[0], "Risk", "Crash test", f"Lost less in {wins} of {len(crashes)}",
         "the big stock-market falls since 2008 · blue: Portfolio · red: SPY",
         f"<div class='crashes'>{pairs}</div>", wide=True, name="Crashes")
    chips = "".join(f"<span class='chip'>{c}</span>" for c in (
        CHOICE[strategy], f"{state['vol_target_pp']}% target", f"{state['vol_window']}-day window",
        f"{state['threshold_pp']} pp", f"{state['review'].lower()}", f"base {state['base_pp']}%",
        f"{state['cost_bp']} bp", f"{years[0]}–{years[1]}", f"vs {CHOICE[reference]}"))
    tile(r3[1], "Setup", "Your settings", "Adjust", "every page follows these", f"<div class='chips'>{chips}</div>")

    hist, cash = result["histories"], result["cash"]
    sharpe = {c: engine.metrics(hist[c], hist[reference], cash)["sharpe"] for c in (strategy, MONTHLY, MARKET)}
    top = max(max(sharpe.values()), 0.01)
    rows = "".join(
        f"<div class='hb'><span>{label[c] if c != strategy else 'Portfolio'}</span>"
        f"<i style='width:{max(v, 0) / top * 100:.0f}%;background:{blue if c == strategy else grey}'></i>"
        f"<b>{v:.2f}</b></div>" for c, v in sharpe.items())
    r4 = st.columns(3)
    tile(r4[0], "Performance", "Sharpe ratio", f"{m['sharpe']:.2f}",
         f"beta {m['beta']:.2f} · volatility {m['ann_vol']:.1%}", f"<div class='hbars'>{rows}</div>")
    tile(r4[1], "Compare", "Side by side", "Two scenarios", "change any setting and race them",
         spark([wealth[strategy].to_numpy(), wealth[MONTHLY].to_numpy()], [(blue, 2.2, "", 1), (grey, 1.8, "", 1)]))
    steps = "".join(f"<div class='st'><i></i><b>{a}</b><span>{b}</span></div>" for a, b in (
        ("Close t", "measure"), ("Signal", "new weight"), ("Close t+1", "trade")))
    tile(r4[2], "Method", "How it works", "Rules and data", "no look-ahead · 5 bp a side",
         f"<div class='steps'>{steps}</div>")


def growth_page(state, result, wealth, strategy, reference, label):
    st.toggle("Log scale", key="log_scale")
    st.plotly_chart(wealth_chart(wealth, strategy, reference, state["log_scale"], label), key="wealth_chart",
                    config=PLOT_CONFIG, use_container_width=True)
    note(f"Growth of $1 · lower panel: {label[strategy]} minus {label[reference]} · click a name to show or hide it",
         "Each line starts at $1 on the last close before the chosen period. Benchmark C uses the brake's average "
         "weights at these settings, so it is an ex-post benchmark. Drag to zoom, double-click to reset.")


CRASHES = (  # (name, month-end before the fall, month-end at the low): the big US stock falls in the sample
    ("2008 crisis", "2007-12", "2009-02"), ("2011 euro crisis", "2011-04", "2011-09"),
    ("2015–16 sell-off", "2015-05", "2016-02"), ("2018 Q4", "2018-09", "2018-12"),
    ("2020 Covid", "2020-01", "2020-03"), ("2022 inflation", "2021-12", "2022-09"),
)


def crash_returns(wealth, strategy):
    """Return of the strategy and of SPY through each crash that lies inside the chosen period."""
    months = wealth.index.to_period("M").astype(str)
    w = wealth.set_axis(months)
    rows = []
    for name, start, low in CRASHES:
        if start in w.index and low in w.index:
            rows.append((name, w.loc[low, strategy] / w.loc[start, strategy] - 1, w.loc[low, MARKET] / w.loc[start, MARKET] - 1))
    return pd.DataFrame(rows, columns=["crash", "strategy", "spy"])


def crash_chart(crashes, strategy, label=LABEL):
    fig = go.Figure()
    fig.add_bar(y=crashes["crash"], x=crashes["spy"], name=label[MARKET], orientation="h", marker_color="#FF6B5E",
                hovertemplate="%{y}: %{x:.1%}<extra>SPY</extra>")
    fig.add_bar(y=crashes["crash"], x=crashes["strategy"], name=label[strategy], orientation="h",
                marker_color=COLORS[strategy], hovertemplate="%{y}: %{x:.1%}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.35, hovermode="closest")
    styled(fig, (min(crashes["spy"].min(), crashes["strategy"].min()) * 1.12, 0), y_title="", height=360, percent=True)
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickformat=None, range=None, minallowed=None, maxallowed=None)
    return fig


def risk_page(wealth, strategy, reference, label):
    crashes = crash_returns(wealth, strategy)
    if not crashes.empty:
        wins = int((crashes["strategy"] > crashes["spy"]).sum())
        st.markdown(f"<div class='section-title'>Lost less than SPY in {wins} of {len(crashes)} crashes</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(crash_chart(crashes, strategy, label), key="crash_chart", config=PLOT_CONFIG,
                        use_container_width=True)
        note("From the month-end before each fall to its month-end low",
             "Fixed crash windows of the US stock market. Month-end wealth, net of costs. A crash near retirement "
             "hurts most because there is little time left to recover.")
    st.plotly_chart(drawdown_chart(wealth, strategy, reference, label), key="drawdown_chart", config=PLOT_CONFIG,
                    use_container_width=True)
    dd = drawdowns(wealth).min()
    note("Worst fall: " + " · ".join(f"{label[c]} {dd[c]:.1%}" for c in dd.index),
         "Month-end wealth relative to its previous peak.")


def allocation_page(state, result, strategy):
    review, base_pp = state["review"], state["base_pp"]
    spy = result["allocation"]["SPY"]
    low = spy.idxmin()
    if strategy == BRAKE:
        st.markdown(f"<div class='section-title'>In crises the money moved to T-bills: stocks fell to "
                    f"{spy.min():.0%} in {low:%b %Y}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='section-title'>Back to {base_pp}/{100 - base_pp} whenever stocks drift "
                    f"{state['threshold_pp']} pp</div>", unsafe_allow_html=True)
    st.plotly_chart(allocation_chart(result, base_pp / 100), key="allocation_chart", config=PLOT_CONFIG,
                    use_container_width=True)
    on = int(result["brake_on"].iloc[:-1].sum()) if strategy == BRAKE else 0
    note(f"Bonds (IEF) are {100 - base_pp}%, or 0% while the bond switch is on · green: stocks the brake moved to T-bills · "
         "red bands: stock-market crises",
         (f"The brake was on (SPY volatility above {state['vol_target_pp']}%) at {on} review closes ({review.lower()} "
          "review). " if strategy == BRAKE else "") + "Orders are placed at a review close and executed at the next "
         "session's close.")
    trades = trades_table(result)
    t1, t2, t3 = st.columns(3)
    t1.metric("Trades in the window", f"{result['trade_count']:,}")
    t2.metric("Total fees on $10,000", f"${10_000 * result['cost']:,.2f}")
    t3.metric("Turnover per year", f"{result['stats']['turnover_per_year']:.1%}")
    if trades.empty:
        st.info("No trades in this window.")
    else:
        money = st.column_config.NumberColumn(format="%+.2f")
        st.dataframe(trades, hide_index=True, use_container_width=True, column_config={
            "SPY weight at signal (%)": st.column_config.NumberColumn(format="%.2f"),
            "SPY weight before trade (%)": st.column_config.NumberColumn(format="%.2f"),
            "Turnover (%)": st.column_config.NumberColumn(format="%.1f"),
            "SPY traded ($)": money, "IEF traded ($)": money, "BIL traded ($)": money,
            "Cost ($)": st.column_config.NumberColumn(format="%.2f"),
        })
        st.caption("Dollar amounts for an account worth $10,000 at the start of the window. "
                   "Positive = bought, negative = sold.")


def annual_page(result, shown, strategy, reference, label):
    st.plotly_chart(annual_chart(shown, reference, label), key="annual_chart", config=PLOT_CONFIG,
                    use_container_width=True)
    yearly = annual_returns(result["histories"][[strategy, reference]])
    beat = (yearly[strategy] > yearly[reference]).sum()
    st.caption(f"{label[strategy]} beat {label[reference]} in {beat} of {len(yearly)} calendar years. "
               f"The outlined bars are {label[strategy]}.")


def performance_page(result, shown, strategy, reference, label):
    table = performance_table(shown, result["cash"], reference, strategy, label)
    main_col = label[strategy]
    styled_table = table.style.set_properties(
        subset=[main_col], **{"background-color": "rgba(0,113,227,0.08)", "font-weight": "bold"})
    st.dataframe(styled_table, hide_index=True, use_container_width=True, height=600)
    note(f"Highlighted: <strong>{main_col}</strong>",
         "Monthly net returns. Mean and alpha ×12; volatility, tracking error, Sharpe, Sortino and IR ×√12; beta not "
         "annualised; rf = BIL. — = not applicable, n.a. = undefined. Rows marked 'app only' are extra descriptive "
         "statistics that are not in the prospectus.")


def monte_carlo_page(state, mc, strategy, reference):
    c1, c2 = st.columns([2.2, 1.6], vertical_alignment="bottom")
    c1.slider("Horizon (years)", 5, 20, key="mc_years")
    c2.segmented_control("Paths shown", MC_SHOWN, key="mc_shown",
                         help=f"How many of the {MC_PATHS:,} simulated paths to draw. Only a sample is drawn; every "
                              "number on this page uses all of them.")
    h, shown = state["mc_years"], state["mc_shown"] or MC_SHOWN[-1]
    st.plotly_chart(cloud_chart(mc, strategy, shown), key="cloud_chart", config=PLOT_CONFIG,
                    use_container_width=True)
    note(f"{shown:,} of {MC_PATHS:,} simulated paths · indicative sample",
         f"Seed {engine.MC_SEED}, {h}-year horizon from ${engine.OPENING_WEALTH:,.0f}. Block bootstrap of 12-month "
         "blocks of joint daily returns 2008–2025, 12 warm-up months, all strategies on the same paths. Uses the "
         "prospectus rules (15% target, 21 days, 5 pp, 5 bp), not the Setup sliders. It only recombines 2008–2025 "
         "and has no contributions or withdrawals.")
    st.plotly_chart(histogram_chart(mc, strategy, reference), key="mc_histogram", config=PLOT_CONFIG,
                    use_container_width=True)
    mc_table = mc["table"].rename(index=LABEL)
    mc_table.columns = ["Median final", "5th percentile", "95th percentile", "P(final < start)",
                        "P(drawdown > 20%)", f"P(beat {LABEL[MONTHLY]})"]
    st.dataframe(mc_table.style.format({c: "${:,.0f}" for c in mc_table.columns[:3]} |
                                       {c: "{:.1%}" for c in mc_table.columns[3:]}),
                 use_container_width=True)
    note(f"{MC_PATHS:,} paths per strategy",
         "P(drawdown > 20%) = share of paths with a month-end drawdown over 20% at any point.")


def method_page(state, px, source):
    review, base_pp = state["review"], state["base_pp"]
    meta = cached_fingerprint(px, source)
    st.markdown(f"""
- **Data**: daily adjusted closes for SPY, IEF and BIL, {meta['first_session']} to {meta['last_session']}
  ({meta['daily_sessions']:,} sessions). Source: **{meta['price_source']}**.
  Price fingerprint (SHA-256): `{meta['price_panel_sha256']}`. The prospectus notebook prints the same fingerprint.
- **The Portfolio (volatility brake)**: at each review close ({review.lower()}; the prospectus uses monthly), SPY volatility =
  sd of the last {state['vol_window']} daily returns up to that close × √252. SPY target = {base_pp}% ×
  min(1, {state['vol_target_pp']}% / volatility); IEF {100 - base_pp}%, or 0% while the **correlation switch** is on
  (SPY and IEF daily returns positively correlated over the last three calendar months, so bonds stopped hedging);
  BIL the rest. Trade at the **next session's close** if the SPY or IEF weight is ≥ {state['threshold_pp']} pp from
  target, the SPY target moved ≥ {state['threshold_pp']} pp, or the switch flipped (no look-ahead).
- **Variant A (plain band, no brake)**: back to {base_pp}/{100 - base_pp} when the SPY weight is ≥ {state['threshold_pp']} pp from
  {base_pp}% at a review close.
- **Buy-and-hold**: {BUY_HOLD.split()[0]} bought at the start and never rebalanced (benchmark choice).
- **Benchmark C (same-exposure mix)**: the brake's average month-end weights at these settings, reset monthly. It is chosen after the fact, so it
  is a yardstick for the brake's timing, not an investable rule.
- **Costs**: charged on every dollar bought and sold and paid out of the portfolio (self-financing).
- **Consistency**: every number comes from the same `engine.py` that the submitted notebook embeds, and the tests
  check that the default view reproduces the notebook's published results.
""")
    st.toggle("Use live Yahoo Finance prices", key="live_prices",
              help="Off (default): the frozen price snapshot behind the prospectus, so every number matches the "
                   "PDF. On: download today's adjusted closes from Yahoo Finance; numbers can then differ slightly.")


def download_button(state, result, source, strategy, reference):
    years = tuple(state["years"])
    date = datetime.now(timezone.utc).date().isoformat()
    csv = result["daily"].assign(
        generated_utc=date, source=source, evaluation_period=f"{years[0]}–{years[1]}", reference=reference,
        strategy=strategy, vol_target_pct=state["vol_target_pp"], vol_window=state["vol_window"],
        threshold_pp=state["threshold_pp"], cost_bp_per_side=state["cost_bp"], review=state["review"],
        base_weight=state["base_pp"] / 100,
    )
    st.download_button("Download scenario CSV", csv.to_csv(index_label="date"),
                       file_name=f"vol-brake-scenario-{date}.csv", mime="text/csv")


def main():
    st.set_page_config(page_title="65/35 Volatility Brake Lab", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    state = st.session_state
    for key, value in DEFAULTS.items():
        state.setdefault(key, value)
        # Re-assigning keeps a widget's value while its page is not shown (Streamlit drops unrendered widget state).
        state[key] = state[key]
    state.setdefault("entered", False)
    state.setdefault("nav", "Home")
    state["nav"] = state["nav"] or "Home"  # keep the page while the menu widget is hidden (home page)

    if not state["entered"]:
        cover()
        return

    first_visit = not state.get("loaded")
    started = time.monotonic()
    splash = st.empty()
    if first_visit:
        splash.markdown(SPLASH, unsafe_allow_html=True)
    try:
        px, source = load_prices(state["live_prices"])
    except ValueError as exc:
        splash.empty()
        st.error(str(exc))
        st.stop()

    # Read the widget state first so the heavy work finishes before anything is drawn.
    strategy, reference = state["strategy"], state["reference"]
    base_pp, review = state["base_pp"], state["review"]
    scenario_b = tuple(state[f"b2_{k}"] for k in ("strategy", "vol_target_pp", "vol_window", "threshold_pp",
                                                   "review", "base_pp", "cost_bp")) if state["compare"] else None
    settings = (strategy, state["vol_target_pp"], state["vol_window"], state["threshold_pp"], state["cost_bp"],
                tuple(state["years"]), reference, review, base_pp, scenario_b)
    result = cached_scenario(px, source, RESULT_VERSION, *settings)
    label = names(base_pp)
    ready = state.setdefault("mc_ready", set())
    if not first_visit and state["mc_years"] not in ready:  # a new horizon takes a few seconds: show why
        splash.markdown(MC_LOADER.replace("{years}", str(state["mc_years"])), unsafe_allow_html=True)
    mc = cached_mc(px, source, state["mc_years"])
    ready.add(state["mc_years"])
    if first_visit:  # let the drawing animation play at least once after Enter
        time.sleep(max(0.0, 2.2 - (time.monotonic() - started)))
    state["loaded"] = True
    splash.empty()

    page = state["nav"] or "Home"
    if page != "Home":  # the home hero carries the name
        st.markdown("<div class='brand'>The Portfolio<span>65/35 with a volatility brake and a bond switch · Nova SBE 2270</span></div>",
                    unsafe_allow_html=True)
    if page != "Home":  # sections are reached from the home cards; inside a section, one way back
        st.button("← Back to menu", key="to_home", on_click=go_to, args=("Home",))
    if state["live_prices"] and source != "Yahoo Finance":
        st.warning("Live Yahoo Finance prices are unavailable or incomplete. "
                   "Using the validated price snapshot of the prospectus notebook.", icon="⚠️")

    years = tuple(state["years"])
    if page != "Home":
        st.markdown(f"<div class='page-title'>{page}</div>", unsafe_allow_html=True)
    if page not in ("Setup", "Home"):
        s1, s2 = st.columns([6, 1])
        s1.markdown(f"<div class='settings-line'>{settings_line(state, label)}</div>", unsafe_allow_html=True)
        s2.button("Change", key="to_setup", on_click=go_to, args=("Setup",), use_container_width=True)

    shown = result["histories"].drop(columns=SCENARIO_B, errors="ignore")
    wealth = result["wealth"].drop(columns=SCENARIO_B, errors="ignore")
    m, ref_m = result["metrics"], result["reference_metrics"]
    final, ref_final = result["wealth"][strategy].iloc[-1], result["wealth"][reference].iloc[-1]
    if page != "Home":
        kpis = st.container(border=True, key="glass_kpis")
        k = kpis.columns(5)
        k[0].metric("Final value per $1", f"${final:.2f}", f"{final - ref_final:+.2f} vs {label[reference]}")
        k[1].metric("CAGR", f"{m['cagr']:.2%}", f"{(m['cagr'] - ref_m['cagr']) * 100:+.2f} pp")
        k[2].metric("Worst month-end drawdown", f"{m['max_dd']:.2%}",
                    f"{(m['max_dd'] - ref_m['max_dd']) * 100:+.1f} pp", delta_color="inverse")
        k[3].metric("Trading cost per year", f"{result['cost_bp_per_year']:.2f} bp")
        k[4].metric("Trades", f"{result['trade_count']:,}")
        kpis.caption(f"Adjusted daily closes from {source} · {years[0]}–{years[1]} · USD, before personal taxes · "
                     f"relative measures vs {label[reference]}")
        st.divider()

    if page == "Home":
        home_page(state, label, result, mc, strategy, reference)
    elif page == "Setup":
        controls()
        st.caption("Change any assumption here; every page uses these settings. Reset goes back to the "
                   "prospectus settings.")
        download_button(state, result, source, strategy, reference)
    elif page == "Growth":
        growth_page(state, result, wealth, strategy, reference, label)
    elif page == "Risk":
        risk_page(wealth, strategy, reference, label)
    elif page == "Allocation":
        allocation_page(state, result, strategy)
    elif page == "Annual returns":
        annual_page(result, shown, strategy, reference, label)
    elif page == "Performance":
        performance_page(result, shown, strategy, reference, label)
    elif page == "Compare":
        compare_tab(result, label, state)
    elif page == "Monte Carlo":
        monte_carlo_page(state, mc, strategy, reference)
    elif page == "Method":
        method_page(state, px, source)


if __name__ == "__main__":
    main()
