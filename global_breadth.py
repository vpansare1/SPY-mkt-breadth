#!/usr/bin/env python
"""
Global country-level breadth: % of countries (equal-weighted) and % of world market cap
(cap-weighted) with positive 1M/3M/6M/12M momentum.

Each country is represented by a US-listed country ETF (mostly iShares MSCI country ETFs,
which track the same MSCI country indexes that make up MSCI ACWI). For four large emerging
markets an older US-listed fund stands in before the ETF launched, chained by returns.

Momentum uses total-return (dividend-adjusted) prices in US dollars.

Cap weights: today's country weights in MSCI ACWI (from the iShares ACWI holdings file),
rolled back through history by each country's price change (price-only, not dividends):
    weight_c(t) ~ ACWI weight_c(today) x price_c(t) / price_c(today)
This reproduces how relative market values move with prices, but not changes from new
listings or index inclusions (e.g. China A-shares, Saudi Arabia), so early emerging-market
weights are only approximate.

As with the stock-level breadth, a country counts only once its series has 12 months of
history, in every window and in both weightings.
"""

import os

import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from plotly.subplots import make_subplots

import MarketBreadth as mb
from intl_coverage_test import fetch_holdings

# country -> (name in the ACWI holdings file, tickers newest first). The first ticker is
# used from its launch; each later one only extends history back before the one above it.
COUNTRIES = {
    'United States': ('United States', ['SPY']),
    'Japan': ('Japan', ['EWJ']),
    'United Kingdom': ('United Kingdom', ['EWU']),
    'Canada': ('Canada', ['EWC']),
    'France': ('France', ['EWQ']),
    'Germany': ('Germany', ['EWG']),
    'Switzerland': ('Switzerland', ['EWL']),
    'Netherlands': ('Netherlands', ['EWN']),
    'Australia': ('Australia', ['EWA']),
    'Sweden': ('Sweden', ['EWD']),
    'Italy': ('Italy', ['EWI']),
    'Spain': ('Spain', ['EWP']),
    'Hong Kong': ('Hong Kong', ['EWH']),
    'Singapore': ('Singapore', ['EWS']),
    'Belgium': ('Belgium', ['EWK']),
    'Austria': ('Austria', ['EWO']),
    'Denmark': ('Denmark', ['EDEN']),
    'Finland': ('Finland', ['EFNL']),
    'Norway': ('Norway', ['NORW']),
    'Ireland': ('Ireland', ['EIRL']),
    'Israel': ('Israel', ['EIS']),
    'New Zealand': ('New Zealand', ['ENZL']),
    'China': ('China', ['MCHI', 'FXI', 'MCHFX']),
    'Taiwan': ('Taiwan', ['EWT', 'TWN']),
    'India': ('India', ['INDA', 'EPI', 'MINDX', 'IFN']),
    'South Korea': ('Korea (South)', ['EWY', 'KF']),
    'Brazil': ('Brazil', ['EWZ']),
    'South Africa': ('South Africa', ['EZA']),
    'Mexico': ('Mexico', ['EWW']),
    'Saudi Arabia': ('Saudi Arabia', ['KSA']),
    'Indonesia': ('Indonesia', ['EIDO']),
    'Thailand': ('Thailand', ['THD']),
    'Malaysia': ('Malaysia', ['EWM']),
    'Poland': ('Poland', ['EPOL']),
    'United Arab Emirates': ('United Arab Emirates', ['UAE']),
    'Qatar': ('Qatar', ['QAT']),
    'Kuwait': ('Kuwait', ['KWT']),
    'Turkey': ('Turkey', ['TUR']),
    'Chile': ('Chile', ['ECH']),
    'Philippines': ('Philippines', ['EPHE']),
    'Greece': ('Greece', ['GREK']),
    'Peru': ('Peru', ['EPU']),
}
# Older stand-in funds (mutual funds / closed-end funds, not index ETFs)
STAND_INS = {
    'MCHFX': 'Matthews China Fund (mutual fund)',
    'TWN': 'Taiwan Fund (closed-end fund)',
    'IFN': 'India Fund (closed-end fund)',
    'MINDX': 'Matthews India Fund (mutual fund)',
    'KF': 'Korea Fund (closed-end fund)',
}
START_DATE = '1996-01-01'          # iShares country ETFs launched March 1996
SKIP_LAUNCH_DAYS = 20              # ignore each fund's first month of trading
MIN_COUNTRIES = 10
ACWI_URL = 'https://www.blackrock.com/us/individual/products/239600/ishares-msci-acwi-etf/latest-holdings.csv'
WEIGHTS_FILE = 'global_country_weights_history.csv'
DASHBOARD_FILE = 'global_mkt_breadth_dash.html'


# ---------------------------------------------------------------- data

def download_prices():
    tickers = sorted({t for _, ts in COUNTRIES.values() for t in ts})
    data = yf.download(tickers, start=START_DATE, interval='1d', auto_adjust=False,
                       progress=False, threads=True, group_by='column')
    adj, close = data['Adj Close'], data['Close']
    for df in (adj, close):
        idx = pd.DatetimeIndex(df.index)
        df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return adj, close


def splice(tickers, adj, close):
    """Chain a country's funds into one total-return series and one price-only series.
    Returns (tr, px, segments) where segments = [(ticker, first date used)]."""
    tr = px = None
    segments = []
    for t in tickers:
        if t not in adj.columns:
            continue
        s_tr = adj[t].dropna().iloc[SKIP_LAUNCH_DAYS:]
        # price-only series for weights: ETFs use unadjusted closes; stand-in funds use
        # adjusted, since their payouts include capital gains that aren't market moves
        s_px = (adj[t] if t in STAND_INS else close[t]).dropna().iloc[SKIP_LAUNCH_DAYS:]
        if len(s_tr) < 30:
            continue
        if tr is None:
            tr, px = s_tr, s_px
            segments.append((t, s_tr.index[0]))
            continue
        t0 = tr.index[0]
        before_tr, before_px = s_tr.loc[:t0], s_px.loc[:t0]
        if before_tr.empty or s_tr.index[0] >= t0 or (t0 - before_tr.index[-1]).days > 5:
            continue                                    # doesn't extend history or doesn't overlap
        k_tr, k_px = tr.iloc[0] / before_tr.iloc[-1], px.iloc[0] / before_px.iloc[-1]
        tr = pd.concat([s_tr[s_tr.index < t0] * k_tr, tr])
        px = pd.concat([s_px[s_px.index < t0] * k_px, px])
        segments.append((t, s_tr.index[0]))
    return tr, px, segments


def acwi_country_weights(as_of):
    """Today's MSCI ACWI country weights (%), saved to a history file; falls back to the
    last saved snapshot if the download fails."""
    hist = pd.read_csv(WEIGHTS_FILE, index_col=0) if os.path.exists(WEIGHTS_FILE) else pd.DataFrame()
    try:
        h = fetch_holdings('ACWI', [ACWI_URL])
        w = h.groupby('Location')['Weight'].sum()
        hist[as_of] = w
        hist = hist[sorted(hist.columns, key=lambda c: pd.to_datetime(c))]
        hist.to_csv(WEIGHTS_FILE)
        print(f"  Saved ACWI country weights for {as_of} to {WEIGHTS_FILE}")
        return w
    except Exception as e:
        if hist.empty:
            raise
        print(f"  ACWI download failed ({e!r}); using saved weights from {hist.columns[-1]}")
        return hist[hist.columns[-1]].dropna()


# ---------------------------------------------------------------- breadth

def breadth_tables(tr, px, acwi_w, acwi_total):
    """Equal- and cap-weighted breadth per window, plus coverage."""
    eligible = mb.calculate_momentum(tr, mb.MOMENTUM_WINDOWS['12M']).notna()
    # Historical weights: today's ACWI weight rolled back by price-only change
    w_hist = px.div(px.iloc[-1]).mul(acwi_w.reindex(px.columns), axis=1)

    eq, cap = {}, {}
    for name, days in mb.MOMENTUM_WINDOWS.items():
        mom = mb.calculate_momentum(tr, days).where(eligible)
        n = mom.notna().sum(axis=1)
        eq[name] = ((mom > 0).sum(axis=1) / n * 100).where(n >= MIN_COUNTRIES)
        w = w_hist.where(mom.notna())
        cap[name] = (w.where(mom > 0).sum(axis=1) / w.sum(axis=1) * 100).where(n >= MIN_COUNTRIES)

    coverage = pd.DataFrame({
        'n': eligible.sum(axis=1),
        'pct_weight': eligible.mul(acwi_w.reindex(tr.columns).fillna(0), axis=1).sum(axis=1) / acwi_total * 100,
    })
    return pd.DataFrame(eq).dropna(how='all'), pd.DataFrame(cap).dropna(how='all'), coverage


def plot_breadth(breadth, coverage, title, subtitle, output_file):
    windows = list(mb.MOMENTUM_WINDOWS)
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        row_heights=[1, 1, 1, 1, 0.8],
                        subplot_titles=[f'{w} Momentum Breadth' for w in windows] +
                                       ["Coverage: countries counted (12+ months of history)"])
    for i, (w, color) in enumerate(zip(windows, ['steelblue', 'darkgreen', 'darkorange', 'crimson']), 1):
        fig.add_trace(go.Scatter(x=breadth.index, y=breadth[w], name=w, showlegend=False,
                                 line=dict(color=color, width=1.6),
                                 hovertemplate=f'{w} breadth: ' + '%{y:.1f}%<extra></extra>'), row=i, col=1)
        fig.add_hline(y=50, line_dash='dash', line_color='red', line_width=1, opacity=0.7, row=i, col=1)
        fig.add_hrect(y0=0, y1=10, fillcolor='red', opacity=0.1, line_width=0, row=i, col=1)
        fig.add_hrect(y0=90, y1=100, fillcolor='green', opacity=0.1, line_width=0, row=i, col=1)
        fig.update_yaxes(title_text='Breadth (%)', range=[0, 100], row=i, col=1)

    cov = coverage.loc[coverage.index >= breadth.index[0]]
    fig.add_trace(go.Scatter(x=cov.index, y=cov['pct_weight'], name="% of today's ACWI weight",
                             line=dict(color='#444', width=1.8), customdata=cov['n'],
                             hovertemplate="Coverage: %{y:.1f}% of today's ACWI weight "
                                           "(%{customdata:.0f} countries)<extra></extra>"), row=5, col=1)
    fig.update_yaxes(title_text='Coverage (%)', range=[0, 105], row=5, col=1)
    fig.update_xaxes(showgrid=True, gridcolor='lightgray', dtick='M24')
    fig.update_yaxes(showgrid=True, gridcolor='lightgray')
    fig.update_layout(title_text=f'{title}<br><sup>{subtitle}</sup>', title_font_size=17,
                      height=1500, width=1100, hovermode='x unified', plot_bgcolor='white',
                      legend=dict(orientation='h', yanchor='top', y=-0.03, xanchor='left', x=0))
    mb.add_crosshairs(fig)
    fig.write_html(output_file)
    print(f"Saved '{output_file}'")
    return fig


def universe_table(segments, acwi_w, tr, latest_mom):
    rows = []
    for country, (acwi_name, _) in COUNTRIES.items():
        segs = segments.get(country, [])
        funds = ' ← '.join(f"{t} ({d:%Y-%m})" + (f" [{STAND_INS[t]}]" if t in STAND_INS else '')
                           for t, d in segs)
        rows.append([country, f"{acwi_w.get(acwi_name, float('nan')):.2f}",
                     funds or 'no data', f"{latest_mom.get(country, float('nan')):+.1f}%"])
    rows.sort(key=lambda r: -float(r[1]) if r[1] != 'nan' else 0)
    cols = ['Country', 'ACWI weight today (%)', 'Fund(s) used, with first month (newest first)',
            '12M momentum']
    fig = go.Figure(go.Table(
        columnwidth=[1.2, 1, 4.5, 0.9],
        header=dict(values=cols, fill_color='#1f2937', font=dict(color='white'), align='left'),
        cells=dict(values=list(zip(*rows)), align='left', height=24)))
    fig.update_layout(height=60 + 26 * len(rows), width=1100, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def main():
    print("Downloading country fund prices...")
    adj, close = download_prices()

    tr, px, segments = {}, {}, {}
    for country, (_, tickers) in COUNTRIES.items():
        s_tr, s_px, segs = splice(tickers, adj, close)
        if s_tr is None:
            print(f"  {country}: no usable data")
            continue
        tr[country], px[country], segments[country] = s_tr, s_px, segs
        print(f"  {country:22s} " + ' <- '.join(f"{t} from {d:%Y-%m-%d}" for t, d in segs))
    tr, px = pd.DataFrame(tr).sort_index(), pd.DataFrame(px).sort_index()
    tr = mb.drop_incomplete_trailing_days(tr).ffill(limit=5)
    px = px.reindex(tr.index).ffill(limit=5)
    as_of = tr.index[-1].strftime('%Y-%m-%d')

    acwi = acwi_country_weights(as_of)
    acwi_w = pd.Series({c: acwi.get(name, 0.0) for c, (name, _) in COUNTRIES.items() if c in tr.columns})
    print(f"\n  Countries tracked: {len(tr.columns)}, covering {acwi_w.sum() / acwi.sum() * 100:.1f}% of ACWI weight")

    eq, cap, coverage = breadth_tables(tr, px, acwi_w, acwi.sum())
    print(f"\n  Breadth from {eq.index[0].date()} to {eq.index[-1].date()}")
    print("  Equal-weighted latest (%):", eq.iloc[-1].round(1).to_dict())
    print("  Cap-weighted latest (%):  ", cap.iloc[-1].round(1).to_dict())
    mom_now = pd.DataFrame({w: (tr.iloc[-1] / tr.iloc[-1 - d] - 1) * 100 for w, d in mb.MOMENTUM_WINDOWS.items()})
    mom_now['last_price_date'] = [tr[c].last_valid_index().date() for c in tr.columns]
    print("\n  Latest momentum by country (% , USD total return):")
    print(mom_now.round(1).sort_values('12M', ascending=False).to_string())
    print("\n  Countries counted (first trading day of each year):")
    for y, r in coverage.groupby(coverage.index.year).first().iterrows():
        print(f"  {y}  {int(r['n']):3d} countries  {r['pct_weight']:5.1f}% of today's ACWI weight")

    fig_eq = plot_breadth(eq, coverage, 'Global Equal-Weighted Country Breadth (% of countries with positive momentum)',
                          'One vote per country; US-listed country funds, total return in USD; a country counts once it has 12+ months of history',
                          'global_equal_weighted_breadth.html')
    fig_cap = plot_breadth(cap, coverage, 'Global Cap-Weighted Country Breadth (% of world market cap with positive momentum)',
                           "Weights: today's MSCI ACWI country weights rolled back by each country's price change "
                           "(early emerging-market weights approximate)", 'global_cap_weighted_breadth.html')
    latest_12m = (tr.iloc[-1] / tr.iloc[-1 - mb.MOMENTUM_WINDOWS['12M']] - 1) * 100
    fig_tbl = universe_table(segments, acwi, tr, latest_12m)
    mb.save_fig_json(fig_eq, 'global_equal', as_of)
    mb.save_fig_json(fig_cap, 'global_cap', as_of)
    mb.build_dashboard([('Equal-Weighted Country Breadth', fig_eq),
                        ('Cap-Weighted Country Breadth', fig_cap),
                        ('Countries and Funds Used', fig_tbl)],
                       as_of=as_of, output_file=DASHBOARD_FILE, title='Global Country Breadth Dashboard')


if __name__ == '__main__':
    main()
