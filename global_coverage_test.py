#!/usr/bin/env python
"""
Data-availability check for country-level global breadth (manual workflow, commits nothing).

1. Yahoo history (first/last date, rows) for candidate country ETFs and older stand-in
   funds (mutual funds / closed-end funds) that could extend history before an ETF launched.
2. World Bank market capitalisation of listed domestic companies (CM.MKT.LCAP.CD) by country.
3. Current MSCI ACWI country weights from the iShares ACWI holdings file.
"""

import io
import json

import pandas as pd
import requests
import yfinance as yf

HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                         '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}

# country -> (ISO3, [candidate tickers: ETFs first, then possible earlier stand-ins])
CANDIDATES = {
    'United States': ('USA', ['SPY', 'IVV', 'VFINX', 'VTSMX']),
    'Japan': ('JPN', ['EWJ', 'FJPNX']),
    'United Kingdom': ('GBR', ['EWU']),
    'Canada': ('CAN', ['EWC', 'FICDX']),
    'France': ('FRA', ['EWQ']),
    'Germany': ('DEU', ['EWG']),
    'Switzerland': ('CHE', ['EWL']),
    'Netherlands': ('NLD', ['EWN']),
    'Australia': ('AUS', ['EWA']),
    'Sweden': ('SWE', ['EWD']),
    'Italy': ('ITA', ['EWI']),
    'Spain': ('ESP', ['EWP']),
    'Hong Kong': ('HKG', ['EWH']),
    'Singapore': ('SGP', ['EWS']),
    'Belgium': ('BEL', ['EWK']),
    'Austria': ('AUT', ['EWO']),
    'Denmark': ('DNK', ['EDEN']),
    'Finland': ('FIN', ['EFNL']),
    'Norway': ('NOR', ['ENOR', 'NORW']),
    'Ireland': ('IRL', ['EIRL']),
    'Israel': ('ISR', ['EIS']),
    'New Zealand': ('NZL', ['ENZL']),
    'Portugal': ('PRT', ['PGAL']),
    'China': ('CHN', ['MCHI', 'FXI', 'GXC', 'MCHFX']),
    'Taiwan': ('TWN', ['EWT', 'TWN']),
    'India': ('IND', ['INDA', 'EPI', 'MINDX', 'IFN', 'IIF']),
    'South Korea': ('KOR', ['EWY', 'MAKOX', 'KF']),
    'Brazil': ('BRA', ['EWZ']),
    'South Africa': ('ZAF', ['EZA']),
    'Mexico': ('MEX', ['EWW', 'MXF']),
    'Saudi Arabia': ('SAU', ['KSA']),
    'Indonesia': ('IDN', ['EIDO']),
    'Thailand': ('THA', ['THD']),
    'Malaysia': ('MYS', ['EWM']),
    'Poland': ('POL', ['EPOL']),
    'United Arab Emirates': ('ARE', ['UAE']),
    'Qatar': ('QAT', ['QAT']),
    'Kuwait': ('KWT', ['KWT']),
    'Turkey': ('TUR', ['TUR']),
    'Chile': ('CHL', ['ECH', 'CH']),
    'Philippines': ('PHL', ['EPHE']),
    'Greece': ('GRC', ['GREK']),
    'Peru': ('PER', ['EPU']),
    'Colombia': ('COL', ['GXG', 'ICOL']),
    'Egypt': ('EGY', ['EGPT']),
    'Hungary': ('HUN', []),
    'Czech Republic': ('CZE', []),
}

ACWI_URL = 'https://www.blackrock.com/us/individual/products/239600/ishares-msci-acwi-etf/latest-holdings.csv'
WB_URL = ('https://api.worldbank.org/v2/country/all/indicator/CM.MKT.LCAP.CD'
          '?format=json&per_page=20000&date=1988:2025')


def yahoo_history():
    tickers = sorted({t for _, ts in CANDIDATES.values() for t in ts})
    data = yf.download(tickers, period='max', interval='1d', auto_adjust=True,
                       progress=False, threads=True, group_by='column')['Close']
    rows = []
    for country, (iso, ts) in CANDIDATES.items():
        for t in ts:
            s = data[t].dropna() if t in data else pd.Series(dtype=float)
            rows.append({'Country': country, 'Ticker': t,
                         'First': s.index[0].date() if len(s) else None,
                         'Last': s.index[-1].date() if len(s) else None, 'Rows': len(s)})
    df = pd.DataFrame(rows)
    print("\nYAHOO HISTORY")
    print(df.to_string(index=False))
    df.to_csv('global_cov_yahoo.csv', index=False)


def world_bank():
    r = requests.get(WB_URL, timeout=60)
    print(f"\nWorld Bank: HTTP {r.status_code}, {len(r.content)} bytes")
    js = r.json()
    recs = [{'iso3': d['countryiso3code'], 'country': d['country']['value'],
             'year': int(d['date']), 'cap_usd': d['value']} for d in js[1] if d['value'] is not None]
    wb = pd.DataFrame(recs)
    wanted = {iso for iso, _ in CANDIDATES.values()}
    wb = wb[wb['iso3'].isin(wanted)]
    summary = wb.groupby('iso3').agg(first=('year', 'min'), last=('year', 'max'), n=('year', 'count'))
    latest = wb.sort_values('year').groupby('iso3').last()
    summary['latest_cap_bn'] = (latest['cap_usd'] / 1e9).round(0)
    missing = sorted(wanted - set(summary.index))
    print("\nWORLD BANK MARKET CAP COVERAGE (years with data)")
    print(summary.sort_values('latest_cap_bn', ascending=False).to_string())
    print("No World Bank data for:", missing)
    gaps = {iso: sorted(set(range(g['year'].min(), g['year'].max() + 1)) - set(g['year']))
            for iso, g in wb.groupby('iso3')}
    print("Interior gaps:", {k: v for k, v in gaps.items() if v})
    wb.to_csv('global_cov_worldbank.csv', index=False)


def acwi_weights():
    r = requests.get(ACWI_URL, headers=HEADERS, timeout=60)
    print(f"\nACWI holdings: HTTP {r.status_code}, {r.headers.get('Content-Type')}, {len(r.content)} bytes")
    lines = r.content.decode('utf-8-sig', errors='replace').splitlines()
    start = next(i for i, l in enumerate(lines) if 'Ticker' in l and 'Weight' in l and l.count(',') >= 5)
    print("  ", next((l for l in lines[:start] if 'as of' in l.lower()), ''))
    df = pd.read_csv(io.StringIO('\n'.join(lines[start:])), on_bad_lines='skip', dtype=str)
    df = df[df['Asset Class'].str.strip().str.lower().eq('equity')]
    df['Weight'] = pd.to_numeric(df['Weight (%)'].str.replace(',', ''), errors='coerce')
    w = df.groupby('Location')['Weight'].sum().sort_values(ascending=False)
    print("\nACWI COUNTRY WEIGHTS (%)")
    print(w.round(2).to_string())
    w.to_csv('global_cov_acwi.csv')


if __name__ == '__main__':
    for step in (acwi_weights, world_bank, yahoo_history):
        try:
            step()
        except Exception as e:
            print(f"\nERROR in {step.__name__}: {e!r}")
