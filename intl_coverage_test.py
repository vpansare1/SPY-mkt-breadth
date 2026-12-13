#!/usr/bin/env python
"""
Coverage test for international breadth (developed ex-US and emerging markets).

Downloads the daily holdings files of iShares EFA (MSCI EAFE) and EEM (MSCI Emerging
Markets), converts each holding's local ticker + exchange to a Yahoo Finance symbol, and
checks how much of each fund (by count and by weight) yfinance returns usable prices for.

Nothing is committed. Outputs (uploaded as a workflow artifact):
  intl_coverage_summary.csv   - coverage by fund and exchange
  intl_coverage_holdings.csv  - every holding with its Yahoo symbol and result
"""

import io
import re
import sys
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# Holdings file URLs, tried in order (BlackRock's current address first, older one as fallback)
FUNDS = {
    'EFA': ['https://www.blackrock.com/us/individual/products/239623/ishares-msci-eafe-etf/latest-holdings.csv',
            'https://www.ishares.com/us/products/239623/ishares-msci-eafe-etf/'
            '1467271812596.ajax?fileType=csv&fileName=EFA_holdings&dataType=fund'],
    'EEM': ['https://www.blackrock.com/us/individual/products/239637/ishares-msci-emerging-markets-etf/latest-holdings.csv',
            'https://www.ishares.com/us/products/239637/ishares-msci-emerging-markets-etf/'
            '1467271812596.ajax?fileType=csv&fileName=EEM_holdings&dataType=fund'],
}
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                         '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}

# Exchange name (lowercase substring) -> (Yahoo suffix, zero-pad width for numeric tickers).
# First match wins, so more specific names come first.
EXCHANGE_RULES = [
    ('kosdaq', '.KQ', 6), ('korea', '.KS', 6),
    ('gretai', '.TWO', 0), ('taipei exchange', '.TWO', 0), ('taiwan', '.TW', 0),
    ('tokyo', '.T', 0), ('hong kong', '.HK', 4), ('shanghai', '.SS', 6), ('shenzhen', '.SZ', 6),
    ('national stock exchange of india', '.NS', 0), ('bombay', '.BO', 0),
    ('singapore', '.SI', 0), ('asx', '.AX', 0), ('australia', '.AX', 0), ('new zealand', '.NZ', 0),
    ('london', '.L', 0), ('paris', '.PA', 0), ('amsterdam', '.AS', 0), ('brussels', '.BR', 0),
    ('lisbon', '.LS', 0), ('dublin', '.IR', 0), ('irish', '.IR', 0),
    ('milan', '.MI', 0), ('italiana', '.MI', 0), ('xetra', '.DE', 0), ('deutsche', '.DE', 0),
    ('frankfurt', '.F', 0), ('swiss', '.SW', 0), ('six ', '.SW', 0), ('madrid', '.MC', 0),
    ('mercado continuo', '.MC', 0), ('stockholm', '.ST', 0), ('helsinki', '.HE', 0),
    ('copenhagen', '.CO', 0), ('oslo', '.OL', 0), ('wiener', '.VI', 0), ('vienna', '.VI', 0),
    ('tel aviv', '.TA', 0), ('sao paulo', '.SA', 0), ('b3 ', '.SA', 0), ('bovespa', '.SA', 0),
    ('johannesburg', '.JO', 0), ('saudi', '.SR', 4), ('mexicana', '.MX', 0),
    ('thailand', '.BK', 0), ('malaysia', '.KL', 4), ('indonesia', '.JK', 0),
    ('philippine', '.PS', 0), ('santiago', '.SN', 0), ('istanbul', '.IS', 0),
    ('athens', '.AT', 0), ('warsaw', '.WA', 0), ('budapest', '.BD', 0), ('prague', '.PR', 0),
    ('qatar', '.QA', 0), ('kuwait', '.KW', 0), ('dubai', '.AE', 0), ('abu dhabi', '.AE', 0),
    ('egypt', '.CA', 0), ('cairo', '.CA', 0), ('colombia', '.CL', 0), ('lima', '.LM', 0),
    ('nasdaq omx nordic', '.ST', 0), ('xbsp', '.SA', 0), ('bse ltd', '.BO', 0),
    ('new york', '', 0), ('nyse', '', 0), ('nasdaq', '', 0),
]
# Alternate suffixes to try when the primary symbol returns nothing
ALTERNATES = {'.TW': ['.TWO'], '.TWO': ['.TW'], '.KS': ['.KQ'], '.KQ': ['.KS'],
              '.NS': ['.BO'], '.BO': ['.NS'], '.AE': ['.AD'], '.IR': ['.L', '.AS']}

MIN_DAYS = 200           # need about a year of prices (12M momentum)
MAX_STALE_DAYS = 10      # latest price must be recent


def fetch_holdings(fund, urls):
    for url in urls:
        try:
            return parse_holdings(fund, url)
        except Exception as e:
            print(f"{fund}: {url[:90]}... failed: {e!r}")
    raise RuntimeError(f"no working holdings URL for {fund}")


def col(df, *keys):
    """First column whose name contains any of the keys (case-insensitive)."""
    for c in df.columns:
        if any(k in c.lower() for k in keys):
            return c
    return None


def parse_holdings(fund, url):
    r = requests.get(url, headers=HEADERS, timeout=60)
    print(f"{fund}: HTTP {r.status_code}, {r.headers.get('Content-Type')}, "
          f"{len(r.content)} bytes, final URL {r.url[:120]}")
    r.raise_for_status()
    text = r.content.decode('utf-8-sig', errors='replace')
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines)
                  if 'Ticker' in l and 'Weight' in l and l.count(',') >= 5), None)
    if start is None:
        print(f"{fund}: no holdings header found. First 800 characters of the response:")
        print(text[:800])
        raise ValueError('holdings header not found')
    as_of = next((l for l in lines[:start] if 'as of' in l.lower()), '').replace('"', '').strip()
    df = pd.read_csv(io.StringIO('\n'.join(lines[start:])), on_bad_lines='skip', dtype=str)
    df.columns = [c.strip() for c in df.columns]
    print(f"{fund}: columns {list(df.columns)}")
    ticker_c, weight_c, exch_c, asset_c = col(df, 'ticker'), col(df, 'weight'), col(df, 'exchange'), col(df, 'asset class')
    if not (ticker_c and weight_c and exch_c):
        raise ValueError('missing ticker/weight/exchange column')
    df = df.rename(columns={ticker_c: 'Ticker', exch_c: 'Exchange'})
    if col(df, 'name') and 'Name' not in df.columns:
        df = df.rename(columns={col(df, 'name'): 'Name'})
    if asset_c:
        df = df[df[asset_c].astype(str).str.strip().str.lower().eq('equity')].copy()
    df['Weight'] = pd.to_numeric(df[weight_c].astype(str).str.replace(',', '').str.replace('%', ''), errors='coerce')
    df = df[df['Weight'].notna() & df['Ticker'].notna()].copy()
    df['Fund'] = fund
    print(f"{fund}: {len(df)} equity holdings, weight {df['Weight'].sum():.1f}% ({as_of})")
    return df


def to_yahoo(ticker, exchange):
    """Return (symbol, suffix) or (None, None) when the exchange is not recognised."""
    t = str(ticker).strip().rstrip('.').upper()
    ex = f"{str(exchange).lower()} "
    for key, suffix, pad in EXCHANGE_RULES:
        if key in ex:
            if pad and t.isdigit():
                t = t.zfill(pad)
            if suffix == '.BK':
                t = re.sub(r'[.-](R|F|NVDR)$', '', t)   # Thai NVDR / foreign-board markers
            if suffix == '.IS':
                t = re.sub(r'\.E$', '', t)              # Turkish '.E' equity marker
            t = t.replace('*', '')                        # Mexican series marker (WALMEX*)
            t = re.sub(r'[\s/.]+', '-', t)               # BT.A -> BT-A, NOVO B -> NOVO-B
            return t + suffix, suffix
    return None, None


def download_closes(symbols, chunk=150):
    """Close prices for symbols, batched. Returns DataFrame (dates x symbols)."""
    frames = []
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        for attempt in range(3):
            try:
                data = yf.download(batch, period='18mo', interval='1d', auto_adjust=True,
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
    return pd.concat(frames, axis=1) if frames else pd.DataFrame()


def usable(series, today):
    s = series.dropna()
    if len(s) < MIN_DAYS:
        return False
    last = s.index[-1].tz_localize(None) if s.index.tz is not None else s.index[-1]
    return (today - last).days <= MAX_STALE_DAYS


def main():
    holdings = []
    for fund, urls in FUNDS.items():
        try:
            holdings.append(fetch_holdings(fund, urls))
        except Exception as e:
            print(f"ERROR fetching {fund} holdings: {e}")
    if not holdings:
        sys.exit("No holdings downloaded")
    h = pd.concat(holdings, ignore_index=True)

    mapped = h.apply(lambda r: to_yahoo(r['Ticker'], r['Exchange']), axis=1)
    h['Yahoo'] = [m[0] for m in mapped]
    h['Suffix'] = [m[1] for m in mapped]

    unknown = h[h['Yahoo'].isna()]
    if len(unknown):
        print("\nUnrecognised exchanges (weight %):")
        print(unknown.groupby(['Fund', 'Exchange'])['Weight'].agg(['count', 'sum']).round(2).to_string())

    today = pd.Timestamp.utcnow().tz_localize(None).normalize()
    symbols = sorted(h['Yahoo'].dropna().unique())
    print(f"\nDownloading {len(symbols)} symbols...")
    closes = download_closes(symbols)
    ok = {s for s in symbols if s in closes.columns and usable(closes[s], today)}

    # Retry failures with alternate suffixes
    retry = {}
    for s in symbols:
        if s in ok:
            continue
        base, dot, suf = s.rpartition('.')
        for alt in ALTERNATES.get('.' + suf if dot else '', []):
            retry[base + alt] = s
    if retry:
        print(f"\nRetrying {len(retry)} alternate symbols...")
        alt_closes = download_closes(sorted(retry))
        for alt_sym, orig in retry.items():
            if orig not in ok and alt_sym in alt_closes.columns and usable(alt_closes[alt_sym], today):
                ok.add(orig)
                h.loc[h['Yahoo'] == orig, 'Yahoo'] = alt_sym
                ok.add(alt_sym)

    # Last resort: look the company up by name in Yahoo's search, keeping only
    # results on the same exchange (Malaysia, Abu Dhabi, Philippines use numeric codes)
    misses = h[~h['Yahoo'].isin(ok) & h['Suffix'].notna() & (h['Weight'] > 0)]
    found = {}
    print(f"\nSearching Yahoo by name for {len(misses)} remaining holdings...")
    for _, r in misses.iterrows():
        suffix = r['Suffix']
        try:
            quotes = yf.Search(str(r['Name']), max_results=10).quotes
        except Exception:
            continue
        cands = [q['symbol'] for q in quotes
                 if q.get('quoteType') == 'EQUITY' and (q['symbol'].endswith(suffix) if suffix else '.' not in q['symbol'])]
        if cands:
            found[r['Yahoo']] = cands[0]
        time.sleep(0.3)
    if found:
        name_closes = download_closes(sorted(set(found.values())))
        n_new = 0
        for orig, sym in found.items():
            if sym in name_closes.columns and usable(name_closes[sym], today):
                h.loc[h['Yahoo'] == orig, 'Yahoo'] = sym
                ok.add(sym)
                n_new += 1
        print(f"  name search found usable prices for {n_new} of {len(misses)}")

    h['Usable'] = h['Yahoo'].isin(ok)
    h['Status'] = np.where(h['Yahoo'].isna(), 'unknown exchange',
                           np.where(h['Usable'], 'ok', 'no/short price data'))

    print("\n" + "=" * 70)
    print("COVERAGE BY FUND")
    print("=" * 70)
    for fund, g in h.groupby('Fund'):
        n_ok, w_ok = g['Usable'].sum(), g.loc[g['Usable'], 'Weight'].sum()
        print(f"{fund}: {n_ok}/{len(g)} holdings ({n_ok / len(g) * 100:.1f}%), "
              f"{w_ok:.1f}% of {g['Weight'].sum():.1f}% weight "
              f"({w_ok / g['Weight'].sum() * 100:.1f}% of fund)")

    summary = (h.groupby(['Fund', 'Exchange'])
                .apply(lambda g: pd.Series({
                    'holdings': len(g), 'ok': int(g['Usable'].sum()),
                    'weight': g['Weight'].sum(), 'weight_ok': g.loc[g['Usable'], 'Weight'].sum()}))
                .reset_index())
    summary['weight_ok_pct'] = (summary['weight_ok'] / summary['weight'] * 100).round(1)
    summary = summary.sort_values(['Fund', 'weight'], ascending=[True, False])
    print("\nCOVERAGE BY EXCHANGE")
    print(summary.round(2).to_string(index=False))

    misses = h[~h['Usable']].sort_values('Weight', ascending=False)
    print("\nEXAMPLE MISSES BY EXCHANGE")
    for (fund, ex), g in misses[misses['Weight'] > 0].groupby(['Fund', 'Exchange']):
        print(f"  {fund} {ex}: " + ', '.join(f"{t}->{y}" for t, y in zip(g['Ticker'].head(5), g['Yahoo'].head(5))))
    print("\nLARGEST MISSING HOLDINGS")
    print(misses[['Fund', 'Ticker', 'Name', 'Exchange', 'Yahoo', 'Weight', 'Status']]
          .head(40).to_string(index=False))

    summary.to_csv('intl_coverage_summary.csv', index=False)
    h.to_csv('intl_coverage_holdings.csv', index=False)
    print("\nSaved intl_coverage_summary.csv and intl_coverage_holdings.csv")


if __name__ == '__main__':
    main()
