# Market Breadth Tracker

Daily market breadth for the S&P 500 and for international equities (developed ex-US via
iShares EFA, emerging markets via iShares EEM), run nightly by GitHub Actions.

Breadth = % of stocks (equal-weighted) or % of index weight (cap-weighted) with positive
price momentum over 1, 3, 6 and 12 months.

| Script | Workflow | Data files |
|---|---|---|
| `MarketBreadth.py` (S&P 500) | `MarketBreadth_dailyRun.yml`, 23:17 UTC | `sp500_breadth_history.csv`, `sp500_weights_history.csv` |
| `intl_breadth.py` (EFA, EEM; local currency) | `intl_breadth_dailyRun.yml`, 21:47 UTC | `efa_*.csv`, `eem_*.csv` |

Equal-weighted breadth is recalculated over the full price history on every run.
Cap-weighted breadth is saved one day per run, using that day's index weights, so its
history only grows forward (with a 5-trading-day catch-up for missed days).

## Methodology changes

### 2026-12-13: stocks need 12 months of price history to count

A stock is counted in breadth only once it has at least 12 months of price history. The
rule applies to every window (1M/3M/6M/12M) and to both equal- and cap-weighted breadth,
so on any date all windows are measured on the same group of stocks. Before this change,
a recently listed or recently added stock counted in the shorter windows as soon as it
had enough history for that window.

- **S&P 500 equal-weighted:** fully recalculated each run, so the whole history uses the
  new rule from the 2026-12-13 run onward.
- **S&P 500 cap-weighted (`sp500_breadth_history.csv`):** rows dated **2026-12-10 and
  earlier were calculated without this rule** and were deliberately not recalculated.
  Rows from **2026-12-11 onward** use the rule. Recalculating 2026-12-11 under the rule
  gave identical values (every member at that date already had 12+ months of history),
  so the effect on earlier rows is expected to be small or nil: it only matters on dates
  when a member had less than a year of trading history.
- **International (EFA, EEM):** the rule has applied since inception. The first
  cap-weighted rows (2026-12-07 to 2026-12-11) were recalculated under it on 2026-12-13.
- `backfill_breadth.py` applies the same rule.
