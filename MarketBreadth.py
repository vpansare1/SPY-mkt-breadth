#!/usr/bin/env python
# coding: utf-8

# In[1]:


#market breadth calculator


# In[2]:


import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
import warnings
import os
import json

warnings.filterwarnings('ignore')

# Configuration
LOOKBACK_YEARS = 27
MOMENTUM_WINDOWS = {
    '1M': 21,   # ~1 month of trading days
    '3M': 63,   # ~3 months
    '6M': 126,  # ~6 months
    '12M': 252  # ~12 months
}
DATA_FILE = 'sp500_breadth_history.csv'
WEIGHTS_FILE = 'sp500_weights_history.csv'

def scrape_sp500_components():
    """Get S&P 500 components and calculate weights from market caps"""
    print("Getting S&P 500 components from Wikipedia...")
    
    try:
        # Get constituent list from Wikipedia with proper headers
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
        
        # Use requests to get the HTML with headers, then parse with pandas
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        #parse html tables from the response
        from io import StringIO
        tables = pd.read_html(StringIO(response.text))
        sp500_df = tables[0]
        symbols = sp500_df['Symbol'].tolist()
        
        # Fix symbol formats for yfinance
        symbol_corrections = {
            'BRK.B': 'BRK-B',
            'BF.B': 'BF-B'
        }
        symbols = [symbol_corrections.get(s, s) for s in symbols]
        
        print(f"Found {len(symbols)} components from Wikipedia")
        
        # Calculate weights from market caps
        print("Calculating weights from current market caps...")
        market_caps = {}
        failed = []
        
        for i, symbol in enumerate(symbols, 1):
            if i % 50 == 0:
                print(f"  Progress: {i}/{len(symbols)}")
            
            try:
                ticker = yf.Ticker(symbol)
                info = ticker.info
                market_cap = info.get('marketCap', 0)
                if market_cap > 0:
                    market_caps[symbol] = market_cap
                else:
                    failed.append(symbol)
            except Exception as e:
                failed.append(symbol)
                continue
        
        if failed:
            print(f"  Could not get market cap for {len(failed)} symbols: {failed[:10]}...")
        
        # Calculate weights as percentage of total market cap
        total_cap = sum(market_caps.values())
        weights_dict = {symbol: (cap/total_cap)*100 for symbol, cap in market_caps.items()}
        
        df = pd.DataFrame({
            'symbol': list(weights_dict.keys()),
            'weight': list(weights_dict.values())
        })
        
        print(f"Calculated weights for {len(df)} components")
        print(f"Total weight: {df['weight'].sum():.2f}%")
        
        return df
        
    except Exception as e:
        print(f"Error getting components: {e}")
        print("Falling back to cached weights...")
        
        # Load from existing file if available
        if os.path.exists('sp500_weights_history.csv'):
            weights_df = pd.read_csv('sp500_weights_history.csv', index_col=0)
            latest_date = max(weights_df.columns, key=lambda c: pd.to_datetime(c, format='mixed'))
            latest_weights = weights_df[latest_date].dropna()
            df = pd.DataFrame({
                'symbol': latest_weights.index,
                'weight': latest_weights.values
            })
            print(f"Loaded {len(df)} components from cached weights ({latest_date})")
            return df
        else:
            raise Exception("Cannot get components and no cached weights available")

def download_price_data(symbols, start_date, end_date):
    """Download historical price data for all symbols"""
    print(f"\nDownloading price data from {start_date} to {end_date}...")
    
    # Ticker changes to handle for data continuity
    # Format: (new_ticker, old_ticker, change_date)
    ticker_changes = [
        ('MRSH', 'MMC', '2026-01-14')  # Marsh McLennan ticker change
    ]
    
    all_data = {}
    failed = []
    
    for i, symbol in enumerate(symbols, 1):
        if i % 50 == 0:
            print(f"Progress: {i}/{len(symbols)}")
        
        try:
            # Check if this symbol had a ticker change
            old_symbol = None
            change_date = None
            for new_tick, old_tick, chg_date in ticker_changes:
                if symbol == new_tick:
                    old_symbol = old_tick
                    change_date = pd.to_datetime(chg_date)
                    print(f"  Handling ticker change: {old_symbol} -> {symbol} on {chg_date}")
                    break
            
            if old_symbol:
                # Download historical data using old ticker
                ticker_old = yf.Ticker(old_symbol)
                hist_old = ticker_old.history(start=start_date, end=change_date)
                
                # Download recent data using new ticker
                ticker_new = yf.Ticker(symbol)
                hist_new = ticker_new.history(start=change_date, end=end_date)
                
                # Combine the data
                if not hist_old.empty or not hist_new.empty:
                    hist = pd.concat([hist_old, hist_new])
                    hist = hist[~hist.index.duplicated(keep='last')]  # Remove duplicates
                    hist = hist.sort_index()
                    
                    if len(hist) > 252:
                        all_data[symbol] = hist['Close']
                    else:
                        failed.append(symbol)
                else:
                    failed.append(symbol)
            else:
                # Normal download for symbols without ticker changes
                ticker = yf.Ticker(symbol)
                hist = ticker.history(start=start_date, end=end_date)
                
                if not hist.empty and len(hist) > 252:
                    all_data[symbol] = hist['Close']
                else:
                    failed.append(symbol)
                    
        except Exception as e:
            failed.append(symbol)
            continue
    
    print(f"\nSuccessfully downloaded: {len(all_data)} stocks")
    print(f"Failed: {len(failed)} stocks")
    if failed:
        print(f"Failed symbols: {failed[:10]}...")
    
    # Combine into single DataFrame
    prices_df = pd.DataFrame(all_data)
    return prices_df

def drop_incomplete_trailing_days(prices_df, min_coverage=0.9, lookback=20):
    """Drop trailing days where most stocks have no price yet.

    Yahoo sometimes returns a placeholder row for the current day (before the open or
    before data is finalized) with prices missing for most stocks. Every calculation
    would otherwise treat that day as the latest. A day is kept once at least
    min_coverage of the typical recent ticker count has a price.
    """
    counts = prices_df.notna().sum(axis=1)
    reference = counts.iloc[-lookback:].max()
    dropped = []
    while len(prices_df) > 1 and counts.iloc[len(prices_df) - 1] < min_coverage * reference:
        dropped.append(f"{prices_df.index[-1].strftime('%Y-%m-%d')} ({counts.iloc[len(prices_df) - 1]} of {reference} tickers)")
        prices_df = prices_df.iloc[:-1]
    if dropped:
        print(f"\nDropped incomplete trailing day(s): {', '.join(dropped)}")
    print(f"Latest complete trading day: {prices_df.index[-1].strftime('%Y-%m-%d')}")
    return prices_df

def calculate_momentum(prices_df, window):
    """Calculate rate of change (momentum) over specified window"""
    # ROC = (Price_today - Price_window_ago) / Price_window_ago
    momentum = (prices_df - prices_df.shift(window)) / prices_df.shift(window)
    return momentum

def history_eligibility(prices_df):
    """True where a stock has at least 12 months of price history (a valid 12M momentum).
    Breadth counts only these stocks in every window, so all windows use the same group."""
    return calculate_momentum(prices_df, MOMENTUM_WINDOWS['12M']).notna()

def calculate_equal_weighted_breadth(prices_df, eligible=None):
    """Calculate equal-weighted market breadth for all windows.
    eligible: optional mask of stocks to count on each date (see history_eligibility)."""
    breadth_data = {}
    
    for window_name, window_days in MOMENTUM_WINDOWS.items():
        print(f"Calculating {window_name} momentum...")
        momentum = calculate_momentum(prices_df, window_days)
        if eligible is not None:
            momentum = momentum.where(eligible)
        
        # Count % of stocks with positive momentum each day
        positive_count = (momentum > 0).sum(axis=1)
        total_count = momentum.notna().sum(axis=1)
        breadth_pct = (positive_count / total_count * 100).dropna()
        
        breadth_data[window_name] = breadth_pct
    
    return pd.DataFrame(breadth_data)

def calculate_cap_weighted_breadth(prices_df, weights_df, min_total_weight=90.0, target_date=None,
                                   eligible=None):
    """Calculate market-cap weighted breadth for most recent day.

    Skips any window where total_weight < min_total_weight, which indicates
    a partial data download (silent NaN fill from yfinance). Weights are
    normalized to sum to ~100, so 90.0 means 90% coverage.
    """
    # Latest complete day by default (incomplete trailing days are dropped in main)
    latest_date = prices_df.index[-1] if target_date is None else target_date
    results = []
    
    # Create weight mapping
    weight_map = dict(zip(weights_df['symbol'], weights_df['weight']))
    # Optional: count only stocks marked eligible on this date (e.g. >= 12 months of history)
    if eligible is not None:
        ok = eligible.loc[latest_date]
        weight_map = {k: v for k, v in weight_map.items() if k in ok.index and ok[k]}
    
    for window_name, window_days in MOMENTUM_WINDOWS.items():
        momentum = calculate_momentum(prices_df, window_days)
        latest_momentum = momentum.loc[latest_date]
        
        # Calculate weighted breadth
        total_weight = 0
        positive_weight = 0
        
        for symbol in latest_momentum.index:
            if pd.notna(latest_momentum[symbol]) and symbol in weight_map:
                weight = weight_map[symbol]
                total_weight += weight
                if latest_momentum[symbol] > 0:
                    positive_weight += weight
        
        # Data quality gate: if coverage is too low, the breadth number is meaningless
        if total_weight < min_total_weight:
            print(f"  SKIPPING {window_name} for {latest_date.strftime('%Y-%m-%d')}: "
                  f"total_weight={total_weight:.2f} below threshold {min_total_weight} "
                  f"(likely partial data download)")
            continue
        
        breadth_pct = (positive_weight / total_weight * 100) if total_weight > 0 else 0
        
        results.append({
            'Window': window_name,
            'Date': latest_date.strftime('%Y-%m-%d'),
            'Breadth_Pct': round(breadth_pct, 2),
            'Positive_Weight': round(positive_weight, 2),
            'Total_Weight': round(total_weight, 2)
        })
    
    return pd.DataFrame(results)

def save_cap_weighted_data(new_data, data_file=None):
    """Merge new cap-weighted rows into the history file (default DATA_FILE).

    Rows are replaced by (date, window), comparing parsed dates so '3/2/2026' and
    '2026-03-02' count as the same day. Windows not in new_data are left untouched.
    """
    data_file = data_file or DATA_FILE
    if os.path.exists(data_file):
        existing = pd.read_csv(data_file)
        key = lambda df: list(zip(pd.to_datetime(df['Date'], format='mixed').dt.normalize(), df['Window']))
        new_keys = set(key(new_data))
        existing = existing[[k not in new_keys for k in key(existing)]]
        combined = pd.concat([existing, new_data], ignore_index=True)
    else:
        combined = new_data
    
    combined.to_csv(data_file, index=False)
    print(f"\nSaved cap-weighted data to {data_file}")
    return combined

CATCHUP_TRADING_DAYS = 5

def load_weights_for_date(target_date, fallback_df, max_gap_days=5, weights_file=None):
    """Saved weights from the snapshot nearest target_date (within max_gap_days),
    else fallback_df (today's weights). Returns (weights_df, source description)."""
    weights_file = weights_file or WEIGHTS_FILE
    if os.path.exists(weights_file):
        hist = pd.read_csv(weights_file, index_col=0)
        dates = pd.to_datetime(hist.columns, format='mixed').normalize()
        gaps = abs((dates - pd.Timestamp(target_date).normalize()).days)
        if len(gaps) and gaps.min() <= max_gap_days:
            col = hist.columns[gaps.argmin()]
            w = hist[col].dropna()
            return pd.DataFrame({'symbol': w.index, 'weight': w.values}), f"saved weights from {col}"
    return fallback_df, "current weights (no saved snapshot within 5 days)"

def catch_up_cap_weighted(prices_df, current_weights_df, n_days=CATCHUP_TRADING_DAYS,
                          data_file=None, weights_file=None, eligible=None):
    """Recalculate any of the last n_days trading days that are missing or have fewer
    than all windows in the history file. Returns the number of days filled."""
    data_file = data_file or DATA_FILE
    existing = pd.read_csv(data_file) if os.path.exists(data_file) else pd.DataFrame(columns=['Date', 'Window'])
    saved = pd.to_datetime(existing['Date'], format='mixed').dt.normalize()
    windows_saved = existing.groupby(saved)['Window'].nunique()

    filled = 0
    for d in prices_df.index[-n_days:]:
        day = pd.Timestamp(d.date())
        if windows_saved.get(day, 0) >= len(MOMENTUM_WINDOWS):
            continue
        weights_df, source = load_weights_for_date(day, current_weights_df, weights_file=weights_file)
        print(f"  Filling {day.strftime('%Y-%m-%d')} using {source}")
        rows = calculate_cap_weighted_breadth(prices_df, weights_df, target_date=d, eligible=eligible)
        if rows.empty:
            print(f"    Still below the coverage threshold - leaving {day.strftime('%Y-%m-%d')} for a later run")
            continue
        save_cap_weighted_data(rows, data_file)
        filled += 1
    if filled == 0:
        print(f"  Last {n_days} trading days are complete - nothing to fill")
    return filled

def save_weights_history(weights_df, date_str, weights_file=None, label='S&P 500'):
    """Save constituent weights over time (default WEIGHTS_FILE)"""
    weights_file = weights_file or WEIGHTS_FILE
    # Create a DataFrame with symbol as index and date as column
    weights_for_date = weights_df.set_index('symbol')['weight']
    weights_for_date.name = date_str
    
    if os.path.exists(weights_file):
        # Load existing weights history
        existing = pd.read_csv(weights_file, index_col=0)
        
        # Check if this date already exists
        if date_str in existing.columns:
            print(f"  Updating weights for {date_str} in {weights_file}")
            existing[date_str] = weights_for_date
            combined = existing
        else:
            print(f"  Adding new date {date_str} to {weights_file}")
            # Add new column
            combined = existing.copy()
            combined[date_str] = weights_for_date
    else:
        # Create new file
        print(f"  Creating new weights history file: {weights_file}")
        combined = pd.DataFrame(weights_for_date)
    
    # Sort columns by date
    combined = combined[sorted(combined.columns, key=lambda c: pd.to_datetime(c, format='mixed'))]
    
    # Save with symbols as rows, dates as columns
    combined.to_csv(weights_file)
    print(f"Saved {label} weights history to {weights_file}")
    print(f"  Total symbols tracked: {len(combined)}")
    print(f"  Total dates recorded: {len(combined.columns)}")
    
    return combined

def plot_equal_weighted_breadth(breadth_df, label='S&P 500', output_file='sp500_equal_weighted_breadth.html'):
    """Create 4 separate interactive plots for equal-weighted breadth"""
    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=[f'{window} Momentum Breadth' for window in MOMENTUM_WINDOWS.keys()],
        vertical_spacing=0.08
    )
    
    windows = list(MOMENTUM_WINDOWS.keys())
    
    colors = ['steelblue', 'darkgreen', 'darkorange', 'crimson']
    
    for i, (window, color) in enumerate(zip(windows, colors), 1):
        # Main breadth line
        fig.add_trace(
            go.Scatter(
                x=breadth_df.index,
                y=breadth_df[window],
                name=window,
                line=dict(color=color, width=2),
                showlegend=False,
                hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                              '<b>Breadth</b>: %{y:.1f}%<br>' +
                              '<extra></extra>'
            ),
            row=i, col=1
        )
        
        # 50% reference line
        fig.add_hline(
            y=50, line_dash="dash", line_color="red", line_width=1,
            opacity=0.7, row=i, col=1
        )
        
        # Shaded regions for extreme readings
        fig.add_hrect(
            y0=0, y1=10, fillcolor="red", opacity=0.1,
            line_width=0, row=i, col=1
        )
        fig.add_hrect(
            y0=90, y1=100, fillcolor="green", opacity=0.1,
            line_width=0, row=i, col=1
        )
    
    # Update axes
    for i in range(1, 5):
        fig.update_xaxes(title_text="Date", row=i, col=1, showgrid=True, gridwidth=1, dtick="M12", gridcolor='lightgray')
        fig.update_yaxes(
            title_text="Breadth (%)", 
            row=i, col=1, 
            range=[0, 100],
            showgrid=True, 
            gridwidth=1, 
            gridcolor='lightgray'
        )
    
    fig.update_layout(
        title_text=f'{label} Equal-Weighted Market Breadth (% Stocks with Positive Momentum)',
        title_font_size=18,
        height=1400,
        width=1100,
        hovermode='x unified'
    )
    
    add_crosshairs(fig)
    fig.write_html(output_file)
    print(f"\nSaved interactive equal-weighted breadth plots to '{output_file}'")
    fig.show()
    return fig

MEDIAN_MOMENTUM_WINDOWS = ['1M', '12M']
MEDIAN_MIN_STOCKS = 50  # skip days with too few stocks to make a meaningful median

def download_index_prices(start_date, end_date, symbol='SPY'):
    """Download the cap-weighted index proxy (SPY) for comparison"""
    try:
        hist = yf.Ticker(symbol).history(start=start_date, end=end_date)
        if hist.empty:
            print(f"WARNING: no price data for {symbol}")
            return None
        return hist['Close']
    except Exception as e:
        print(f"WARNING: could not download {symbol}: {e}")
        return None

def calculate_median_momentum(prices_df, index_prices=None):
    """Cross-sectional median and quartiles of stock momentum, plus the index's own momentum.

    Returns a DataFrame with columns like '1M_median', '1M_p25', '1M_p75', '1M_index', '1M_spread'
    (spread = index momentum minus median stock momentum, in percentage points).
    """
    out = {}
    for window_name in MEDIAN_MOMENTUM_WINDOWS:
        window_days = MOMENTUM_WINDOWS[window_name]
        momentum = calculate_momentum(prices_df, window_days) * 100
        enough = momentum.notna().sum(axis=1) >= MEDIAN_MIN_STOCKS

        out[f'{window_name}_median'] = momentum.median(axis=1).where(enough)
        out[f'{window_name}_p25'] = momentum.quantile(0.25, axis=1).where(enough)
        out[f'{window_name}_p75'] = momentum.quantile(0.75, axis=1).where(enough)

        if index_prices is not None:
            idx = index_prices.reindex(prices_df.index)
            idx_mom = (idx / idx.shift(window_days) - 1) * 100
            out[f'{window_name}_index'] = idx_mom
            out[f'{window_name}_spread'] = idx_mom - out[f'{window_name}_median']

    df = pd.DataFrame(out)
    return df.dropna(how='all', subset=[f'{w}_median' for w in MEDIAN_MOMENTUM_WINDOWS])

def plot_median_momentum(median_df, index_label='SPY'):
    """Median stock momentum vs the cap-weighted index, one panel per window"""
    has_index = f'{MEDIAN_MOMENTUM_WINDOWS[0]}_index' in median_df.columns
    fig = make_subplots(
        rows=len(MEDIAN_MOMENTUM_WINDOWS), cols=1,
        subplot_titles=[f'{w} Momentum: Median Stock vs {index_label}' if has_index
                        else f'{w} Momentum: Median Stock' for w in MEDIAN_MOMENTUM_WINDOWS],
        vertical_spacing=0.10
    )

    for i, window in enumerate(MEDIAN_MOMENTUM_WINDOWS, 1):
        show_legend = (i == 1)

        # Interquartile band (25th-75th percentile of stocks)
        fig.add_trace(go.Scatter(
            x=median_df.index, y=median_df[f'{window}_p75'],
            line=dict(width=0), hoverinfo='skip', showlegend=False,
            legendgroup='iqr'
        ), row=i, col=1)
        fig.add_trace(go.Scatter(
            x=median_df.index, y=median_df[f'{window}_p25'],
            fill='tonexty', fillcolor='rgba(70,130,180,0.15)',
            line=dict(width=0), name='25th-75th pct of stocks',
            showlegend=show_legend, legendgroup='iqr',
            hovertemplate='25th pct: %{y:.1f}%<extra></extra>'
        ), row=i, col=1)

        # Median stock
        fig.add_trace(go.Scatter(
            x=median_df.index, y=median_df[f'{window}_median'],
            line=dict(color='steelblue', width=2), name='Median stock',
            showlegend=show_legend, legendgroup='median',
            hovertemplate='Median stock: %{y:.1f}%<extra></extra>'
        ), row=i, col=1)

        # Cap-weighted index
        if has_index:
            fig.add_trace(go.Scatter(
                x=median_df.index, y=median_df[f'{window}_index'],
                line=dict(color='crimson', width=1.5), name=f'{index_label} (cap-weighted)',
                showlegend=show_legend, legendgroup='index',
                hovertemplate=f'{index_label}: ' + '%{y:.1f}%<extra></extra>'
            ), row=i, col=1)

        fig.add_hline(y=0, line_dash='dash', line_color='gray', line_width=1, row=i, col=1)
        fig.update_xaxes(showgrid=True, gridcolor='lightgray', dtick='M12', row=i, col=1)
        fig.update_yaxes(title_text=f'{window} return (%)', showgrid=True,
                         gridcolor='lightgray', zeroline=False, row=i, col=1)

    fig.update_layout(
        title_text='S&P 500 Median Stock Momentum vs Cap-Weighted Index',
        title_font_size=18,
        height=900,
        width=1100,
        hovermode='x unified',
        plot_bgcolor='white',
        legend=dict(orientation='h', yanchor='bottom', y=1.03, xanchor='left', x=0)
    )

    add_crosshairs(fig)
    fig.write_html('sp500_median_momentum.html')
    print("\nSaved interactive median momentum chart to 'sp500_median_momentum.html'")
    fig.show()
    return fig

def plot_median_vs_index_spread(median_df, index_label='SPY'):
    """Spread = index momentum minus median stock momentum (percentage points).

    Positive = the cap-weighted index is beating the typical stock (narrow, concentrated leadership).
    Negative = the typical stock is beating the index (broad participation).
    """
    if f'{MEDIAN_MOMENTUM_WINDOWS[0]}_spread' not in median_df.columns:
        print(f"\nSkipping median vs {index_label} spread chart: no index data")
        return

    fig = make_subplots(
        rows=len(MEDIAN_MOMENTUM_WINDOWS), cols=1,
        subplot_titles=[f'{w} Spread: {index_label} minus Median Stock' for w in MEDIAN_MOMENTUM_WINDOWS],
        vertical_spacing=0.10
    )

    for i, window in enumerate(MEDIAN_MOMENTUM_WINDOWS, 1):
        spread = median_df[f'{window}_spread']
        fig.add_trace(go.Scatter(
            x=spread.index, y=spread.clip(lower=0), fill='tozeroy',
            fillcolor='rgba(220,20,60,0.20)', line=dict(width=0),
            hoverinfo='skip', showlegend=False
        ), row=i, col=1)
        fig.add_trace(go.Scatter(
            x=spread.index, y=spread.clip(upper=0), fill='tozeroy',
            fillcolor='rgba(46,139,87,0.20)', line=dict(width=0),
            hoverinfo='skip', showlegend=False
        ), row=i, col=1)
        fig.add_trace(go.Scatter(
            x=spread.index, y=spread, line=dict(color='black', width=1.2),
            name=f'{window} spread', showlegend=False,
            hovertemplate=f'{window} spread: ' + '%{y:+.1f} pp<extra></extra>'
        ), row=i, col=1)

        fig.add_hline(y=0, line_color='gray', line_width=1, row=i, col=1)
        fig.update_xaxes(showgrid=True, gridcolor='lightgray', dtick='M12', row=i, col=1)
        fig.update_yaxes(title_text='Spread (pp)', showgrid=True, gridcolor='lightgray',
                         zeroline=False, row=i, col=1)

    fig.update_layout(
        title_text=(f'{index_label} vs Median S&P 500 Stock: Momentum Spread'
                    '<br><sup>Red = index beating typical stock (concentrated) | '
                    'Green = typical stock beating index (broad)</sup>'),
        title_font_size=18,
        height=800,
        width=1100,
        hovermode='x unified',
        plot_bgcolor='white'
    )

    add_crosshairs(fig)
    fig.write_html('sp500_median_vs_spy_spread.html')
    print("Saved interactive median vs index spread chart to 'sp500_median_vs_spy_spread.html'")
    fig.show()
    return fig

def calculate_breadth_spread(breadth_df, cap_history_file=DATA_FILE):
    """Spread = cap-weighted breadth minus equal-weighted breadth, on dates with cap-weighted data.

    Returns a DataFrame indexed by date with one column per momentum window (percentage points).
    """
    if not os.path.exists(cap_history_file):
        return pd.DataFrame()

    cap = pd.read_csv(cap_history_file)
    cap['Date'] = pd.to_datetime(cap['Date'], format='mixed').dt.normalize()
    # Same date can appear twice under different string formats; keep the last one written
    cap = cap.drop_duplicates(subset=['Date', 'Window'], keep='last')
    cap_wide = cap.pivot(index='Date', columns='Window', values='Breadth_Pct')

    eq = breadth_df.copy()
    if eq.index.tz is not None:
        eq.index = eq.index.tz_localize(None)
    eq.index = eq.index.normalize()
    eq = eq[~eq.index.duplicated(keep='last')]

    common = cap_wide.index.intersection(eq.index)
    windows = [w for w in MOMENTUM_WINDOWS if w in cap_wide.columns and w in eq.columns]
    spread = cap_wide.loc[common, windows] - eq.loc[common, windows]
    return spread.sort_index()

def plot_breadth_spread(spread_df):
    """Cap-weighted minus equal-weighted breadth, all windows on one chart"""
    if spread_df.empty or len(spread_df) < 2:
        print("\nNot enough overlapping data to plot the cap- vs equal-weighted breadth spread yet.")
        return

    colors = {'1M': 'steelblue', '3M': 'darkgreen', '6M': 'darkorange', '12M': 'crimson'}
    fig = go.Figure()
    for window in spread_df.columns:
        fig.add_trace(go.Scatter(
            x=spread_df.index, y=spread_df[window], name=window,
            mode='lines+markers', line=dict(color=colors.get(window, 'gray'), width=2),
            marker=dict(size=5),
            hovertemplate=f'{window}: ' + '%{y:+.1f} pp<extra></extra>'
        ))

    fig.add_hline(y=0, line_color='gray', line_width=1)
    fig.update_layout(
        title=('S&P 500 Breadth Spread: Cap-Weighted minus Equal-Weighted'
               '<br><sup>Positive = large caps have broader positive momentum than the typical stock | '
               'Negative = large caps lagging</sup>'),
        title_font_size=18,
        xaxis_title='Date',
        yaxis_title='Spread (pp)',
        hovermode='x unified',
        height=550,
        width=1100,
        plot_bgcolor='white',
        legend=dict(title='Momentum Window', yanchor='top', y=0.99, xanchor='left', x=0.01),
        xaxis=dict(showgrid=True, gridcolor='lightgray', tickmode='auto', nticks=20, tickangle=-45),
        yaxis=dict(showgrid=True, gridcolor='lightgray', zeroline=False)
    )

    add_crosshairs(fig)
    fig.write_html('sp500_breadth_spread.html')
    print("Saved interactive breadth spread chart to 'sp500_breadth_spread.html'")
    fig.show()
    return fig

def plot_cap_weighted_history(history_df, label='S&P 500', output_file='sp500_cap_weighted_breadth_history.html'):
    """Plot historical cap-weighted breadth data"""
    if len(history_df) < 2:
        print("\nNot enough historical data to plot cap-weighted breadth yet.")
        print("Run this script multiple times to build up history.")
        return
    
    fig = go.Figure()
    
    colors = {'1M': 'steelblue', '3M': 'darkgreen', '6M': 'darkorange', '12M': 'crimson'}
    
    # Pivot data for plotting
    for window in MOMENTUM_WINDOWS.keys():
        window_data = history_df[history_df['Window'] == window].copy()
        window_data['Date'] = pd.to_datetime(window_data['Date'], format = "mixed")
        window_data = window_data.sort_values('Date')
        
        fig.add_trace(
            go.Scatter(
                x=window_data['Date'],
                y=window_data['Breadth_Pct'],
                name=window,
                mode='lines+markers',
                line=dict(color=colors.get(window, 'blue'), width=2),
                marker=dict(size=6),
                hovertemplate='<b>%{fullData.name}</b><br>' +
                              '<b>Date</b>: %{x|%Y-%m-%d}<br>' +
                              '<b>Breadth</b>: %{y:.2f}%<br>' +
                              '<extra></extra>'
            )
        )
    
    # 50% reference line
    fig.add_hline(
        y=50, line_dash="dash", line_color="red", line_width=1.5,
        opacity=0.7, annotation_text="50% Reference"
    )
    
    # Shaded regions
    fig.add_hrect(y0=0, y1=10, fillcolor="red", opacity=0.1, line_width=0)
    fig.add_hrect(y0=90, y1=100, fillcolor="green", opacity=0.1, line_width=0)
    
    fig.update_layout(
        title=f'{label} Market-Cap Weighted Breadth Over Time',
        title_font_size=18,
        xaxis_title='Date',
        yaxis_title='Breadth (% of Market Cap with Positive Momentum)',
        hovermode='x unified',
        height=500,
        width=1100,
        legend=dict(
            title='Momentum Window',
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        ),
        plot_bgcolor='white',
        xaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray',tickmode = "auto", nticks = 20, tickangle = -45),
        yaxis=dict(range=[0, 100], showgrid=True, gridwidth=1, gridcolor='lightgray')
    )
    
    add_crosshairs(fig)
    fig.write_html(output_file)
    print(f"Saved interactive cap-weighted breadth history to '{output_file}'")
    fig.show()
    return fig

DRAWDOWN_WINDOW_DAYS = 2520      # rolling 10-year high (~252 trading days x 10)
DRAWDOWN_MIN_DAYS = 252          # newer stocks: measure from their high once they have 1 year of data
DRAWDOWN_THRESHOLDS = [10, 20, 30, 40, 50]

def calculate_drawdowns(prices_df, window=DRAWDOWN_WINDOW_DAYS, min_days=DRAWDOWN_MIN_DAYS):
    """Drawdown (%) of each price series from its rolling high (0 = at the high, -25 = 25% below)"""
    rolling_high = prices_df.rolling(window, min_periods=min_days).max()
    return (prices_df / rolling_high - 1) * 100

def calculate_drawdown_stats(prices_df, index_prices=None):
    """Cross-sectional drawdown distribution, SPY's drawdown, and % of stocks past each threshold.

    Columns: median, p10, p25, p75, p90 (p10 = deepest drawdowns, p90 = shallowest),
    index, spread (index minus median, pp), pct_dd_10 ... pct_dd_50.
    """
    dd = calculate_drawdowns(prices_df)
    counts = dd.notna().sum(axis=1)
    enough = counts >= MEDIAN_MIN_STOCKS

    stats = pd.DataFrame(index=dd.index)
    stats['median'] = dd.median(axis=1)
    for q in (10, 25, 75, 90):
        stats[f'p{q}'] = dd.quantile(q / 100, axis=1)
    for t in DRAWDOWN_THRESHOLDS:
        stats[f'pct_dd_{t}'] = (dd <= -t).sum(axis=1) / counts * 100
    stats = stats.where(enough)

    if index_prices is not None:
        idx = index_prices.reindex(prices_df.index)
        stats['index'] = calculate_drawdowns(idx.to_frame())[idx.name]
        stats['spread'] = stats['index'] - stats['median']

    return stats.dropna(subset=['median'])

def plot_median_drawdown(dd_stats, index_label='SPY'):
    """Median stock drawdown with 25-75 and 10-90 percentile bands, vs SPY"""
    fig = go.Figure()
    bands = [('p90', 'p10', 'rgba(70,130,180,0.10)', '10th-90th pct of stocks'),
             ('p75', 'p25', 'rgba(70,130,180,0.25)', '25th-75th pct of stocks')]
    for upper, lower, color, label in bands:
        fig.add_trace(go.Scatter(
            x=dd_stats.index, y=dd_stats[upper], line=dict(width=0),
            hoverinfo='skip', showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=dd_stats.index, y=dd_stats[lower], fill='tonexty', fillcolor=color,
            line=dict(width=0), name=label, customdata=dd_stats[upper],
            hovertemplate=label + ': %{y:.1f}% to %{customdata:.1f}%<extra></extra>'
        ))

    fig.add_trace(go.Scatter(
        x=dd_stats.index, y=dd_stats['median'], line=dict(color='steelblue', width=2),
        name='Median stock', hovertemplate='Median stock: %{y:.1f}%<extra></extra>'
    ))
    if 'index' in dd_stats.columns:
        fig.add_trace(go.Scatter(
            x=dd_stats.index, y=dd_stats['index'], line=dict(color='crimson', width=1.5),
            name=f'{index_label} (cap-weighted)',
            hovertemplate=f'{index_label}: ' + '%{y:.1f}%<extra></extra>'
        ))

    fig.add_hline(y=0, line_color='gray', line_width=1)
    fig.update_layout(
        title=('S&P 500 Drawdown from Rolling 10-Year High: Median Stock vs ' + index_label +
               '<br><sup>Stocks with under 10 years of history are measured from their high '
               'since listing (min 1 year)</sup>'),
        title_font_size=18,
        yaxis_title='Drawdown (%)',
        hovermode='x unified',
        height=600,
        width=1100,
        plot_bgcolor='white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
        xaxis=dict(showgrid=True, gridcolor='lightgray', dtick='M12'),
        yaxis=dict(showgrid=True, gridcolor='lightgray', zeroline=False, ticksuffix='%')
    )

    add_crosshairs(fig)
    fig.write_html('sp500_median_drawdown.html')
    print("\nSaved interactive median drawdown chart to 'sp500_median_drawdown.html'")
    fig.show()
    return fig

def plot_drawdown_spread(dd_stats, index_label='SPY'):
    """Spread = index drawdown minus median stock drawdown (pp).

    Positive = index closer to its high than the typical stock (concentrated).
    """
    if 'spread' not in dd_stats.columns:
        print(f"\nSkipping drawdown spread chart: no {index_label} data")
        return None

    spread = dd_stats['spread']
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=spread.index, y=spread.clip(lower=0), fill='tozeroy',
        fillcolor='rgba(220,20,60,0.20)', line=dict(width=0),
        hoverinfo='skip', showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=spread.index, y=spread.clip(upper=0), fill='tozeroy',
        fillcolor='rgba(46,139,87,0.20)', line=dict(width=0),
        hoverinfo='skip', showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=spread.index, y=spread, line=dict(color='black', width=1.2),
        name='Spread', showlegend=False,
        hovertemplate='Spread: %{y:+.1f} pp<extra></extra>'
    ))

    fig.add_hline(y=0, line_color='gray', line_width=1)
    fig.update_layout(
        title=(f'Drawdown Spread: {index_label} minus Median S&P 500 Stock'
               '<br><sup>Red = index nearer its high than the typical stock (concentrated) | '
               'Green = typical stock nearer its high than the index</sup>'),
        title_font_size=18,
        yaxis_title='Spread (pp)',
        hovermode='x unified',
        height=500,
        width=1100,
        plot_bgcolor='white',
        xaxis=dict(showgrid=True, gridcolor='lightgray', dtick='M12'),
        yaxis=dict(showgrid=True, gridcolor='lightgray', zeroline=False)
    )

    add_crosshairs(fig)
    fig.write_html('sp500_drawdown_spread.html')
    print("Saved interactive drawdown spread chart to 'sp500_drawdown_spread.html'")
    fig.show()
    return fig

def plot_drawdown_thresholds(dd_stats):
    """% of stocks at least X% below their rolling 10-year high, one line per threshold"""
    colors = ['#f4a259', '#e8702a', '#c9401c', '#962015', '#4f0b0f']  # lighter = shallower
    fig = go.Figure()
    for t, color in zip(DRAWDOWN_THRESHOLDS, colors):
        fig.add_trace(go.Scatter(
            x=dd_stats.index, y=dd_stats[f'pct_dd_{t}'], name=f'{t}%+ drawdown',
            line=dict(color=color, width=1.8),
            hovertemplate=f'{t}%+ dd: ' + '%{y:.1f}% of stocks<extra></extra>'
        ))

    fig.update_layout(
        title=('% of S&P 500 Stocks in Drawdown (from rolling 10-year high)'
               '<br><sup>Click legend entries to show/hide thresholds</sup>'),
        title_font_size=18,
        yaxis_title='% of stocks',
        hovermode='x unified',
        height=600,
        width=1100,
        plot_bgcolor='white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
        xaxis=dict(showgrid=True, gridcolor='lightgray', dtick='M12'),
        yaxis=dict(range=[0, 100], showgrid=True, gridcolor='lightgray', ticksuffix='%')
    )

    add_crosshairs(fig)
    fig.write_html('sp500_drawdown_thresholds.html')
    print("Saved interactive drawdown threshold chart to 'sp500_drawdown_thresholds.html'")
    fig.show()
    return fig

def add_crosshairs(fig):
    """Dotted crosshair lines that follow the cursor on every axis"""
    spike = dict(showspikes=True, spikemode='across', spikesnap='cursor',
                 spikethickness=1, spikedash='dot', spikecolor='#555')
    fig.update_xaxes(**spike, hoverformat='%Y-%m-%d')  # full date in hover label
    fig.update_yaxes(**spike)
    fig.update_layout(spikedistance=-1, hoverdistance=-1)
    return fig

def save_fig_json(fig, name, as_of):
    """Save a chart as fig_<name>.json (with its data date) for the combined dashboard."""
    if fig is None:
        return
    fig = go.Figure(fig)
    fig.update_layout(meta={'as_of': as_of})
    with open(f'fig_{name}.json', 'w') as f:
        f.write(fig.to_json())
    print(f"Saved chart data 'fig_{name}.json'")

DASHBOARD_FILE = 'sp500_mkt_breadth_dash.html'

def build_dashboard(sections, as_of, output_file=DASHBOARD_FILE, title='S&P 500 Market Breadth Dashboard'):
    """Write every chart into one self-contained HTML page.

    sections: list of (title, plotly Figure or None). None entries are skipped.
    plotly.js is embedded once so the page works offline.
    """
    sections = [(name, fig) for name, fig in sections if fig is not None]
    if not sections:
        print("\nNo charts to put in the dashboard.")
        return

    nav, blocks = [], []
    for i, (name, fig) in enumerate(sections):
        anchor = f'chart-{i + 1}'
        nav.append(f'<a href="#{anchor}">{name}</a>')
        chart_html = fig.to_html(full_html=False, include_plotlyjs=(i == 0))
        blocks.append(f'<section id="{anchor}"><h2>{name}</h2>{chart_html}</section>')

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title.replace('&', '&amp;')}</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 0;
         background: #f5f6f8; color: #222; }}
  header {{ background: #1f2937; color: #fff; padding: 18px 24px; }}
  header h1 {{ margin: 0; font-size: 22px; }}
  header p {{ margin: 4px 0 0; color: #cbd5e1; font-size: 14px; }}
  nav {{ position: sticky; top: 0; z-index: 10; background: #fff; border-bottom: 1px solid #ddd;
        padding: 10px 24px; display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; }}
  nav a {{ color: #1d4ed8; text-decoration: none; }}
  nav a:hover {{ text-decoration: underline; }}
  section {{ background: #fff; margin: 20px auto; padding: 12px 16px; max-width: 1160px;
            border: 1px solid #e5e7eb; border-radius: 6px; overflow-x: auto; scroll-margin-top: 50px; }}
  section h2 {{ font-size: 17px; margin: 4px 0 8px; }}
</style>
</head>
<body>
<header>
  <h1>{title.replace('&', '&amp;')}</h1>
  <p>Data as of {as_of} &middot; generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
</header>
<nav>{''.join(nav)}</nav>
{''.join(blocks)}
</body>
</html>"""

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(page)
    print(f"\nSaved combined dashboard with {len(sections)} charts to '{output_file}'")

def main():
    print("=" * 70)
    print("S&P 500 MARKET BREADTH CALCULATOR")
    print("=" * 70)
    
    # 1. Get S&P 500 components and weights
    components_df = scrape_sp500_components()
    symbols = components_df['symbol'].tolist()
    
    # 2. Download historical price data
    end_date = datetime.now()
    start_date = end_date - timedelta(days=LOOKBACK_YEARS*365 + 365)  # Extra buffer
    
    prices_df = download_price_data(symbols, start_date, end_date)

    if prices_df.empty:
        print("ERROR: No price data downloaded. Exiting.")
        return

    prices_df = drop_incomplete_trailing_days(prices_df)
    # Breadth counts a stock only once it has 12 months of history (all windows, both weightings)
    eligible = history_eligibility(prices_df)
    
    # Data quality diagnostics: non-NaN ticker counts for recent dates
    print("\n" + "-" * 70)
    print("DATA QUALITY: Non-NaN ticker counts for recent dates")
    print("-" * 70)
    total_tickers = prices_df.shape[1]
    recent_counts = prices_df.tail(10).notna().sum(axis=1)
    for date, count in recent_counts.items():
        pct = count / total_tickers * 100
        flag = "  <-- LOW COVERAGE" if pct < 90 else ""
        print(f"  {date.strftime('%Y-%m-%d')}: {count}/{total_tickers} ({pct:.1f}%){flag}")
    
    # 3. Calculate equal-weighted breadth
    print("\n" + "=" * 70)
    print("CALCULATING EQUAL-WEIGHTED BREADTH")
    print("=" * 70)
    
    breadth_df = calculate_equal_weighted_breadth(prices_df, eligible)
    
    # Print summary statistics
    print("\n" + "-" * 70)
    print("EQUAL-WEIGHTED BREADTH SUMMARY (Last 5 Years)")
    print("-" * 70)
    recent_breadth = breadth_df.tail(252*5)  # Last 5 years
    summary = recent_breadth.describe().round(2)
    print(summary)
    
    print("\n" + "-" * 70)
    print("CURRENT EQUAL-WEIGHTED BREADTH")
    print("-" * 70)
    print(breadth_df.tail(1).to_string())
    
    # 4. Plot equal-weighted breadth
    fig_eq_breadth = plot_equal_weighted_breadth(breadth_df)

    # 4b. Median stock momentum vs cap-weighted index
    print("\n" + "=" * 70)
    print("CALCULATING MEDIAN STOCK MOMENTUM")
    print("=" * 70)

    spy_prices = download_index_prices(start_date, end_date, 'SPY')
    median_df = calculate_median_momentum(prices_df, spy_prices)

    print("\n" + "-" * 70)
    print("CURRENT MEDIAN STOCK MOMENTUM (%)")
    print("-" * 70)
    print(median_df.tail(1).round(2).T.to_string())

    fig_median = plot_median_momentum(median_df, 'SPY')
    fig_median_spread = plot_median_vs_index_spread(median_df, 'SPY')

    # 4c. Drawdown distribution from rolling 10-year highs
    print("\n" + "=" * 70)
    print("CALCULATING DRAWDOWNS FROM ROLLING 10-YEAR HIGHS")
    print("=" * 70)

    dd_stats = calculate_drawdown_stats(prices_df, spy_prices)

    print("\n" + "-" * 70)
    print("CURRENT DRAWDOWN DISTRIBUTION (%)")
    print("-" * 70)
    print(dd_stats.tail(1).round(2).T.to_string())

    fig_dd = plot_median_drawdown(dd_stats, 'SPY')
    fig_dd_spread = plot_drawdown_spread(dd_stats, 'SPY')
    fig_dd_thresholds = plot_drawdown_thresholds(dd_stats)

    # 5. Calculate cap-weighted breadth for latest day
    print("\n" + "=" * 70)
    print("CALCULATING MARKET-CAP WEIGHTED BREADTH (LATEST DAY)")
    print("=" * 70)
    
    cap_weighted_latest = calculate_cap_weighted_breadth(prices_df, components_df, eligible=eligible)
    fig_cap_history = None
    
    print("\n" + "-" * 70)
    print("MARKET-CAP WEIGHTED BREADTH (CURRENT)")
    print("-" * 70)
    
    if cap_weighted_latest.empty:
        print("No rows passed the data-quality threshold - skipping save for this run.")
    else:
        print(cap_weighted_latest.to_string(index=False))
        
        # 6. Save and plot cap-weighted history
        history_df = save_cap_weighted_data(cap_weighted_latest)
        
        # 7. Save weights history
        print("\n" + "=" * 70)
        print("SAVING S&P 500 WEIGHTS HISTORY")
        print("=" * 70)
        
        latest_date_str = cap_weighted_latest['Date'].iloc[0]
        weights_history = save_weights_history(components_df, latest_date_str)
        

    # 7b. Fill any missing/partial cap-weighted days in the last few trading days
    print("\n" + "=" * 70)
    print(f"CHECKING LAST {CATCHUP_TRADING_DAYS} TRADING DAYS FOR MISSING CAP-WEIGHTED DATA")
    print("=" * 70)
    catch_up_cap_weighted(prices_df, components_df, eligible=eligible)

    # 8. Plot cap-weighted history from the saved file (even if today's row was skipped)
    if os.path.exists(DATA_FILE):
        fig_cap_history = plot_cap_weighted_history(pd.read_csv(DATA_FILE))

    # 9. Cap-weighted minus equal-weighted breadth (uses the saved history, incl. today if saved)
    print("\n" + "=" * 70)
    print("CAP-WEIGHTED vs EQUAL-WEIGHTED BREADTH SPREAD")
    print("=" * 70)
    breadth_spread_df = calculate_breadth_spread(breadth_df)
    if not breadth_spread_df.empty:
        print(f"Overlapping dates: {len(breadth_spread_df)}")
        print("Latest spread (pp):")
        print(breadth_spread_df.tail(1).round(2).to_string())
    fig_breadth_spread = plot_breadth_spread(breadth_spread_df)

    # 10. One page with every chart
    build_dashboard([
        ('Equal-Weighted Breadth', fig_eq_breadth),
        ('Cap-Weighted Breadth', fig_cap_history),
        ('Cap- vs Equal-Weighted Breadth Spread', fig_breadth_spread),
        ('Median Stock Momentum vs SPY', fig_median),
        ('SPY minus Median Stock Spread', fig_median_spread),
        ('Median Stock Drawdown vs SPY', fig_dd),
        ('SPY minus Median Stock Drawdown', fig_dd_spread),
        ('% of Stocks in Drawdown', fig_dd_thresholds),
    ], as_of=prices_df.index[-1].strftime('%Y-%m-%d'))

    # Chart data for the combined US / developed / emerging / global dashboard
    save_fig_json(fig_eq_breadth, 'sp500_equal', prices_df.index[-1].strftime('%Y-%m-%d'))
    save_fig_json(fig_cap_history, 'sp500_cap', prices_df.index[-1].strftime('%Y-%m-%d'))

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\nFiles generated:")
    print(f"  1. sp500_equal_weighted_breadth.html - Interactive equal-weighted breadth charts")
    print(f"  2. {DATA_FILE} - Historical cap-weighted data")
    print(f"  3. {WEIGHTS_FILE} - Historical S&P 500 constituent weights")
    print(f"  4. sp500_cap_weighted_breadth_history.html - Interactive cap-weighted history chart")
    print(f"  5. sp500_median_momentum.html - Median stock momentum vs SPY")
    print(f"  6. sp500_median_vs_spy_spread.html - SPY minus median stock momentum")
    print(f"  7. sp500_breadth_spread.html - Cap-weighted minus equal-weighted breadth")
    print(f"  8. sp500_median_drawdown.html - Median stock drawdown vs SPY (rolling 10-year high)")
    print(f"  9. sp500_drawdown_spread.html - SPY minus median stock drawdown")
    print(f"  10. sp500_drawdown_thresholds.html - % of stocks in 10-50%+ drawdowns")
    print(f"  11. {DASHBOARD_FILE} - All charts on one page")
    print(f"\nRun this script periodically to build up cap-weighted breadth history and track")
    print(f"S&P 500 constituent weight changes over time.")

if __name__ == "__main__":
    main()


# In[3]:


#Can we reasonably use the most recent cap weights to calculate the cap weighted breadth over the past 5 years? I don't think so because 
#look at NVDA - the mkt cap went from 200B to 4.5T from 2020 to 2026


