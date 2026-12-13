#!/usr/bin/env python
"""
International market breadth: developed ex-US (iShares EFA / MSCI EAFE) and emerging
markets (iShares EEM / MSCI Emerging Markets).

For each region:
  - Universe and weights come from the fund's daily holdings file.
  - Prices are in each stock's local currency (yfinance, adjusted closes).
  - Equal-weighted breadth: % of stocks with positive 1M/3M/6M/12M momentum, full history.
  - Cap-weighted breadth: % of fund weight with positive momentum, saved daily from the
    first run onward using that day's actual fund weights (plus the same 5-day catch-up
    as the S&P 500 script).

Files per region (prefix efa_ / eem_):
  <prefix>_breadth_history.csv   cap-weighted breadth history (committed)
  <prefix>_weights_history.csv   daily fund weights by Yahoo symbol (committed)
  <prefix>_symbol_map.csv        holding ticker/exchange -> Yahoo symbol cache (committed)
  <prefix>_equal_weighted_breadth.html, <prefix>_cap_weighted_breadth_history.html
Combined page: intl_mkt_breadth_dash.html
"""

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import MarketBreadth as mb
from intl_coverage_test import FUNDS, ALTERNATES, fetch_holdings, to_yahoo

REGIONS = {
    'EFA': {'label': 'Developed ex-US (EFA)', 'prefix': 'efa'},
    'EEM': {'label': 'Emerging Markets (EEM)', 'prefix': 'eem'},
}
START_DATE = '1997-01-01'    # prices from 1997: stocks need 12 months of history, so readings start in 1998
MIN_STOCKS = 30              # equal-weighted breadth needs at least this many stocks with data;
                             # see the coverage panel for how thin the early years are
MAX_STALE_DAYS = 10          # a symbol counts as live if it has a price within this many days
TRAILING_MIN_COVERAGE = 0.90 # trailing day needs 90% of the usual ticker count: real EEM is ~95% on Fridays (no Gulf), ~81% when only Asia has traded
FFILL_LIMIT = 8              # carry a price across up to 8 missing weekdays (holidays, e.g. Lunar New Year)
DASHBOARD_FILE = 'intl_mkt_breadth_dash.html'


# ---------------------------------------------------------------- prices

def download_history(symbols, start, chunk=150):
    """Adjusted closes (dates x symbols) in local currency, downloaded in batches."""
    frames = []
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        for attempt in range(3):
            try:
                data = yf.download(batch, start=start, interval='1d', auto_adjust=True,
                                   progress=False, threads=True, group_by='column')
                close = data['Close'] if 'Close' in data else data
                if isinstance(close, pd.Series):
                    close = close.to_frame(batch[0])
                frames.append(close)
                break
            except Exception as e:
                print(f"  batch {i // chunk + 1} attempt {attempt + 1} failed: {e}")
                time.sleep(10)
        print(f"  downloaded {min(i + chunk, len(symbols))}/{len(symbols)}")
    if not frames:
        return pd.DataFrame()
    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    idx = pd.DatetimeIndex(prices.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)   # keep each exchange's local trading date
    prices.index = idx.normalize()
    return prices.groupby(level=0).last()


def live_symbols(prices, today):
    """Symbols with at least one price in the last MAX_STALE_DAYS days."""
    if prices.empty:
        return set()
    last = prices.apply(lambda s: s.last_valid_index())
    return {s for s, d in last.items() if d is not None and (today - d).days <= MAX_STALE_DAYS}


def resolve_symbols(holdings, map_file, start, today):
    """Map holdings to Yahoo symbols (cached), download prices, and repair failures with
    alternate suffixes and a name search. Returns (holdings with 'Yahoo', prices)."""
    cache = (pd.read_csv(map_file, dtype=str) if os.path.exists(map_file)
             else pd.DataFrame(columns=['Ticker', 'Exchange', 'Name', 'Yahoo']))
    cached = {(r.Ticker, r.Exchange): r.Yahoo for r in cache.itertuples()}

    h = holdings.copy()
    h['Yahoo'] = [cached.get((t, e)) or to_yahoo(t, e)[0] for t, e in zip(h['Ticker'], h['Exchange'])]
    h['Suffix'] = [to_yahoo(t, e)[1] for t, e in zip(h['Ticker'], h['Exchange'])]
    symbols = sorted(h['Yahoo'].dropna().unique())
    print(f"  {len(symbols)} symbols ({sum(k in cached for k in zip(h['Ticker'], h['Exchange']))} from cache)")
    prices = download_history(symbols, start)
    ok = live_symbols(prices, today)

    # Repair: alternate suffixes, then Yahoo name search on the same exchange
    misses = h[~h['Yahoo'].isin(ok) & h['Suffix'].notna() & (h['Weight'] > 0)]
    if len(misses):
        print(f"  repairing {len(misses)} symbols without recent prices...")
        fixes = {}
        for _, r in misses.iterrows():
            base, dot, suf = str(r['Yahoo']).rpartition('.')
            cands = [base + alt for alt in ALTERNATES.get('.' + suf if dot else '', [])]
            try:
                quotes = yf.Search(str(r['Name']), max_results=10).quotes
                cands += [q['symbol'] for q in quotes if q.get('quoteType') == 'EQUITY' and
                          (q['symbol'].endswith(r['Suffix']) if r['Suffix'] else '.' not in q['symbol'])]
            except Exception:
                pass
            time.sleep(0.3)
            if cands:
                fixes[r['Yahoo']] = cands
        extra_syms = sorted({c for cs in fixes.values() for c in cs} - set(prices.columns))
        if extra_syms:
            extra = download_history(extra_syms, start)
            extra_ok = live_symbols(extra, today)
            fund_price = dict(zip(misses['Yahoo'], pd.to_numeric(
                misses.get('Price', pd.Series(index=misses.index, dtype=str)).astype(str)
                .str.replace(',', ''), errors='coerce')))

            def plausible(orig, cand):
                # Name-search hits must trade near the fund's reported local price
                ref = fund_price.get(orig)
                last = extra[cand].dropna().iloc[-1] if cand in extra else np.nan
                return pd.isna(ref) or ref <= 0 or (0.6 <= last / ref <= 1.6)

            for orig, cands in fixes.items():
                good = next((c for c in cands if c in extra_ok and plausible(orig, c)), None)
                if good:
                    h.loc[h['Yahoo'] == orig, 'Yahoo'] = good
            prices = pd.concat([prices, extra[[c for c in extra.columns if c in extra_ok]]], axis=1)
            prices = prices.loc[:, ~prices.columns.duplicated()]
            ok |= extra_ok

    h['Usable'] = h['Yahoo'].isin(ok)
    # Cache every working mapping (merged with older entries)
    new_cache = pd.concat([cache, h.loc[h['Usable'], ['Ticker', 'Exchange', 'Name', 'Yahoo']]])
    new_cache.drop_duplicates(subset=['Ticker', 'Exchange'], keep='last').to_csv(map_file, index=False)

    w = h['Weight'].sum()
    print(f"  usable: {h['Usable'].sum()}/{len(h)} holdings, "
          f"{h.loc[h['Usable'], 'Weight'].sum() / w * 100:.1f}% of fund weight")
    return h, prices[[c for c in prices.columns if c in ok]]


def prepare_prices(prices):
    """Weekday calendar, drop incomplete trailing days, then carry prices across local
    holidays (up to FFILL_LIMIT weekdays)."""
    prices = prices[prices.index.dayofweek < 5]           # drop Gulf/other weekend sessions
    prices = mb.drop_incomplete_trailing_days(prices, min_coverage=TRAILING_MIN_COVERAGE)  # e.g. Asia trading the next day
    calendar = pd.bdate_range(prices.index.min(), prices.index.max())
    return prices.reindex(calendar).ffill(limit=FFILL_LIMIT)


def eligibility(prices):
    """True where a stock has at least 12 months of price history (a valid 12M momentum).
    Only these stocks count in any window, so every window uses the same group."""
    return mb.calculate_momentum(prices, mb.MOMENTUM_WINDOWS['12M']).notna()


def data_coverage(eligible, h):
    """How much of today's fund is counted in breadth on each date: stock count,
    % of today's holdings, and % of today's fund weight."""
    has_price = eligible
    w = h[h['Usable']].groupby('Yahoo')['Weight'].sum().reindex(eligible.columns).fillna(0)
    return pd.DataFrame({
        'n_stocks': has_price.sum(axis=1),
        'pct_holdings': has_price.sum(axis=1) / len(h) * 100,
        'pct_weight': has_price.mul(w, axis=1).sum(axis=1) / h['Weight'].sum() * 100,
    })


def print_coverage_by_year(coverage):
    yearly = coverage.groupby(coverage.index.year).first()
    print("\n  Share of today's fund counted in breadth (>= 12 months of history), first trading day of each year:")
    print("  Year  Stocks  % of holdings  % of weight")
    for year, r in yearly.iterrows():
        print(f"  {year}  {int(r['n_stocks']):6d}  {r['pct_holdings']:13.1f}  {r['pct_weight']:11.1f}")


def plot_equal_weighted_with_coverage(breadth, coverage, label, output_file):
    """Four breadth panels (1M/3M/6M/12M) plus a data-coverage panel underneath."""
    windows = list(mb.MOMENTUM_WINDOWS)
    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.035,
        row_heights=[1, 1, 1, 1, 0.8],
        subplot_titles=[f'{w} Momentum Breadth' for w in windows] +
                       ["Coverage: share of today's fund counted (stocks with 12+ months of history)"])
    for i, (w, color) in enumerate(zip(windows, ['steelblue', 'darkgreen', 'darkorange', 'crimson']), 1):
        fig.add_trace(go.Scatter(x=breadth.index, y=breadth[w], name=w, line=dict(color=color, width=1.6),
                                 showlegend=False, hovertemplate=f'{w} breadth: ' + '%{y:.1f}%<extra></extra>'),
                      row=i, col=1)
        fig.add_hline(y=50, line_dash='dash', line_color='red', line_width=1, opacity=0.7, row=i, col=1)
        fig.add_hrect(y0=0, y1=10, fillcolor='red', opacity=0.1, line_width=0, row=i, col=1)
        fig.add_hrect(y0=90, y1=100, fillcolor='green', opacity=0.1, line_width=0, row=i, col=1)
        fig.update_yaxes(title_text='Breadth (%)', range=[0, 100], row=i, col=1)

    cov = coverage.loc[coverage.index >= breadth.index[0]]
    fig.add_trace(go.Scatter(x=cov.index, y=cov['pct_weight'], name='% of fund weight',
                             line=dict(color='#444', width=1.8), customdata=cov['n_stocks'],
                             hovertemplate='Coverage: %{y:.1f}% of weight (%{customdata:.0f} stocks)<extra></extra>'),
                  row=5, col=1)
    fig.add_trace(go.Scatter(x=cov.index, y=cov['pct_holdings'], name='% of holdings (count)',
                             line=dict(color='#999', width=1.5, dash='dot'),
                             hovertemplate='Coverage: %{y:.1f}% of holdings<extra></extra>'),
                  row=5, col=1)
    fig.update_yaxes(title_text='Coverage (%)', range=[0, 105], row=5, col=1)
    fig.update_xaxes(showgrid=True, gridcolor='lightgray', dtick='M24')
    fig.update_yaxes(showgrid=True, gridcolor='lightgray')
    fig.update_layout(
        title_text=(f'{label} Equal-Weighted Market Breadth (% Stocks with Positive Momentum, local currency)'
                    '<br><sup>Stocks count once they have 12+ months of history; built from current fund members only, '
                    'so earlier years cover fewer stocks (see bottom panel)</sup>'),
        title_font_size=17, height=1500, width=1100, hovermode='x unified', plot_bgcolor='white',
        legend=dict(orientation='h', yanchor='top', y=-0.03, xanchor='left', x=0))
    mb.add_crosshairs(fig)
    fig.write_html(output_file)
    print(f"\nSaved interactive equal-weighted breadth plots to '{output_file}'")
    return fig


def equal_weighted_breadth(prices, eligible):
    """% of eligible stocks (12+ months of history) with positive momentum per window;
    NaN where fewer than MIN_STOCKS are eligible."""
    out = {}
    for name, days in mb.MOMENTUM_WINDOWS.items():
        mom = mb.calculate_momentum(prices, days).where(eligible)
        n = mom.notna().sum(axis=1)
        out[name] = ((mom > 0).sum(axis=1) / n * 100).where(n >= MIN_STOCKS)
    return pd.DataFrame(out).dropna(how='all')


# ---------------------------------------------------------------- per region

def run_region(fund, cfg, start, today):
    label, prefix = cfg['label'], cfg['prefix']
    data_file, weights_file = f'{prefix}_breadth_history.csv', f'{prefix}_weights_history.csv'
    print("\n" + "=" * 70)
    print(f"{label.upper()}")
    print("=" * 70)

    holdings = fetch_holdings(fund, FUNDS[fund])
    h, raw = resolve_symbols(holdings, f'{prefix}_symbol_map.csv', start, today)
    prices = prepare_prices(raw)
    as_of = prices.index[-1].strftime('%Y-%m-%d')

    # Equal-weighted breadth (full history)
    eligible = eligibility(prices)
    breadth = equal_weighted_breadth(prices, eligible)
    print(f"\n  Equal-weighted breadth from {breadth.index[0].date()} to {breadth.index[-1].date()}")
    print("  Latest (%):", breadth.iloc[-1].round(1).to_dict())
    coverage = data_coverage(eligible, h)
    print_coverage_by_year(coverage)
    fig_eq = plot_equal_weighted_with_coverage(breadth, coverage, label, f'{prefix}_equal_weighted_breadth.html')

    # Cap-weighted breadth with today's actual fund weights
    weights = (h[h['Usable']].groupby('Yahoo')['Weight'].sum().reset_index()
               .rename(columns={'Yahoo': 'symbol', 'Weight': 'weight'}))
    latest = mb.calculate_cap_weighted_breadth(prices, weights, eligible=eligible)
    if latest.empty:
        print("  No cap-weighted rows passed the 90% coverage check - skipping save")
    else:
        print(latest.to_string(index=False))
        mb.save_cap_weighted_data(latest, data_file)
        mb.save_weights_history(weights, latest['Date'].iloc[0], weights_file, label)
    mb.catch_up_cap_weighted(prices, weights, data_file=data_file, weights_file=weights_file,
                             eligible=eligible)

    fig_cap = None
    if os.path.exists(data_file):
        fig_cap = mb.plot_cap_weighted_history(pd.read_csv(data_file), label,
                                               f'{prefix}_cap_weighted_breadth_history.html')
    mb.save_fig_json(fig_eq, f'{prefix}_equal', as_of)
    mb.save_fig_json(fig_cap, f'{prefix}_cap', as_of)
    return as_of, [(f'{label}: Equal-Weighted Breadth', fig_eq),
                   (f'{label}: Cap-Weighted Breadth', fig_cap)]


def main():
    today = pd.Timestamp(datetime.now().date())
    start = START_DATE
    sections, dates = [], []
    for fund, cfg in REGIONS.items():
        try:
            as_of, figs = run_region(fund, cfg, start, today)
            sections += figs
            dates.append(f"{fund} {as_of}")
        except Exception as e:
            print(f"\nERROR in {fund}: {e!r} - continuing with the other region")
    if not sections:
        raise SystemExit("No region completed")
    mb.build_dashboard(sections, as_of=' · '.join(dates), output_file=DASHBOARD_FILE,
                       title='International Market Breadth Dashboard')


if __name__ == '__main__':
    main()
