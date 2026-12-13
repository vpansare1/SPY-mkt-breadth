# Market Breadth Tracker

Daily market breadth for the S&P 500 and for international equities (developed ex-US via
iShares EFA, emerging markets via iShares EEM), run nightly by GitHub Actions.

Breadth = % of stocks (equal-weighted) or % of index weight (cap-weighted) with positive
price momentum over 1, 3, 6 and 12 months.

| Script | Workflow | Data files |
|---|---|---|
| `MarketBreadth.py` (S&P 500) | `MarketBreadth_dailyRun.yml`, 23:17 UTC | `sp500_breadth_history.csv`, `sp500_weights_history.csv` |
| `intl_breadth.py` (EFA, EEM; local currency) | `intl_breadth_dailyRun.yml`, 21:47 UTC | `efa_*.csv`, `eem_*.csv` |
| `global_breadth.py` (42 countries via country funds; USD) | `global_breadth_dailyRun.yml`, 23:27 UTC | `global_country_weights_history.csv` |
| `combine_dashboards.py`: 8-chart page (equal + cap for US, dev ex-US, EM, global) | `combined_dashboard.yml`, runs after each job above | none (artifact `combined_mkt_breadth_dash.html`) |

Equal-weighted breadth is recalculated over the full price history on every run.
Cap-weighted breadth is saved one day per run, using that day's index weights, so its
history only grows forward (with a 5-trading-day catch-up for missed days).

## Global country breadth

Each of 42 countries (99.9% of MSCI ACWI) is represented by a US-listed country fund,
mostly iShares MSCI country ETFs. Where a country's ETF launched later, an older US-listed
fund stands in before it, chained by returns (China: MCHFX before FXI before MCHI; Taiwan:
TWN before EWT; India: IFN, MINDX, EPI before INDA; Korea: KF before EWY). History starts
with the March 1996 country-ETF launches; readings start in 1997 once funds have 12 months
of history. Momentum uses total-return prices in USD.

Cap weights are today's MSCI ACWI country weights (iShares ACWI holdings), rolled back
through history by each country's price change. This tracks relative market values as
prices move, but not changes from new listings or index inclusions, so early
emerging-market weights are approximate. Because the anchor is today's weights, the
whole cap-weighted history is re-derived each run.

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
