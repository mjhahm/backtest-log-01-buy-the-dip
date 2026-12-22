# Backtest Log 1: buying the 20% dip

**Question:** when an S&P 500 stock drops 20%, does buying it and holding to the present beat the market?

**Answer:** it beat SPY, but the dip wasn't the reason. Buying the average S&P 500 stock on the same days did about as well.

| Each $1 invested 1996 to 2026, held to Dec 17, 2026 | Became | Per year |
|---|---|---|
| Buy the 20% dip | $9.03 | 11.6% |
| SPY, bought the same days | $6.64 | 10.2% |
| Average S&P 500 stock, bought the same days | $8.79 | 11.5% |

## The rule

- **Universe:** stocks in the S&P 500 on that day, including ones that later died
- **Signal:** close is 20% or more below the highest close of the past 252 trading days
- **Buy:** $1 at the next day's close, 0.10% cost
- **Repeat dips:** a stock counts again only after setting a new one-year high
- **Sell:** never. Money from buyouts and delistings goes into SPY

## What I learned

- **Survivorship bias is huge.** Using only today's S&P 500 members turns $9.03 into $16.42.
- **A few giants did the work.** The best 1% of buys made 26% of the ending money.
- **Most buys lost to SPY.** Only 38% beat it.
- **Selling after one year loses.** That version made 8.6% a year against 10.1% for SPY.

## Run it

1. Install the packages: `pip install -r requirements.txt`
2. Make two folders next to the scripts, `data` and `results`.
3. Download `prices.parquet`, `membership_intervals.parquet`, `no_trade_days.csv` and `exit_gaps.csv` from the [sp500-data release](https://github.com/Johnbrick123/sp500-data/releases/tag/data) into `data`.
4. Download `us_market_data.csv` from [us-market-data](https://github.com/SteelCerberus/us-market-data/tree/main/data) into `data`.
5. Run either test:

```bash
python hold_forever.py data data/us_market_data.csv results
python backtest_log_01.py data data/us_market_data.csv results
```

The price data updates nightly, so new runs will differ slightly from the numbers above.

## Files

- `hold_forever.py`: the main test, buy and hold to the present
- `backtest_log_01.py`: the sell-after-one-year version, plus shared data loading
- `log01_hold_trades.csv`: all 6,960 buys from the main test

## Limits

- Free price data from a volunteer project. Spot checked, not fully audited.
- Assumes $1 is always ready, even when hundreds of stocks drop at once.
- No taxes. Buys good and bad companies alike.

The bias checks follow the ideas in Ernest Chan's *Quantitative Trading*. This is a learning project, not investment advice.
