#!/usr/bin/env python
"""
Combined breadth dashboard: equal- and cap-weighted breadth for the US (S&P 500),
developed ex-US (EFA), emerging markets (EEM) and global (42 countries) on one page.

Reads the fig_<name>.json chart files saved by MarketBreadth.py, intl_breadth.py and
global_breadth.py (searched recursively under the folder given, default '.'), and writes
combined_mkt_breadth_dash.html. Missing charts are skipped and listed in the log.
"""

import glob
import json
import os
import sys

import plotly.io as pio

import MarketBreadth as mb

OUTPUT_FILE = 'combined_mkt_breadth_dash.html'
# (chart file name, section title, short label for the "data as of" line)
SECTIONS = [
    ('sp500_equal', 'US (S&P 500): Equal-Weighted Breadth', 'US'),
    ('sp500_cap', 'US (S&P 500): Cap-Weighted Breadth', 'US'),
    ('efa_equal', 'Developed ex-US (EFA): Equal-Weighted Breadth', 'Dev ex-US'),
    ('efa_cap', 'Developed ex-US (EFA): Cap-Weighted Breadth', 'Dev ex-US'),
    ('eem_equal', 'Emerging Markets (EEM): Equal-Weighted Breadth', 'EM'),
    ('eem_cap', 'Emerging Markets (EEM): Cap-Weighted Breadth', 'EM'),
    ('global_equal', 'Global (42 Countries): Equal-Weighted Breadth', 'Global'),
    ('global_cap', 'Global (42 Countries): Cap-Weighted Breadth', 'Global'),
]


def main(folder='.'):
    sections, dates, missing = [], {}, []
    for name, title, label in SECTIONS:
        paths = sorted(glob.glob(os.path.join(folder, '**', f'fig_{name}.json'), recursive=True),
                       key=os.path.getmtime)
        if not paths:
            missing.append(name)
            continue
        with open(paths[-1]) as f:
            fig = pio.from_json(f.read())
        as_of = (fig.layout.meta or {}).get('as_of') if isinstance(fig.layout.meta, dict) else None
        if as_of:
            dates.setdefault(label, as_of)
        sections.append((title, fig))
    if missing:
        print("Missing charts (skipped):", ', '.join(missing))
    if not sections:
        raise SystemExit("No chart files found")
    as_of_line = ' · '.join(f'{k} {v}' for k, v in dates.items())
    mb.build_dashboard(sections, as_of=as_of_line, output_file=OUTPUT_FILE,
                       title='Market Breadth: US, Developed ex-US, Emerging Markets, Global')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
