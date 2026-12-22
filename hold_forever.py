"""
Backtest Log 1 (main rule): when an S&P 500 stock drops 20%, buy it and hold to the present
==========================================================================================
Signal   close is 20%+ below the highest close of the past 252 trading days; stock is in the
         S&P 500 that day. One buy per decline: it must set a new one-year high to count again.
Buy      $1 at the NEXT day's close, 10 basis points cost.
Sell     never. If the company is bought out or delisted, the last price (often pennies in a
         bankruptcy) goes into SPY from that day.
Compare  the same $1 on the same day in (a) SPY, (b) the average S&P 500 stock, also held forever.
Needs backtest_log_01.py beside it. Usage: python hold_forever.py DATA_DIR US_MARKET_DATA_CSV OUT_DIR
"""
import numpy as np, pandas as pd
import backtest_log_01 as b
d, P, M, TR, N, T, CM, CE = b.days, b.P, b.M, b.TR, b.N, b.T, b.CM, b.CE
HI = b.W.rolling(252, min_periods=252).max().to_numpy()

def clean(P):
    """After a stock leaves the index the file has some unadjusted reverse splits. Cash out the day before."""
    Q = P.copy(); log = []
    for i in range(N):
        v = np.flatnonzero(~np.isnan(P[:, i])); r = P[v[1:], i] / P[v[:-1], i] - 1
        out = ~M[v[1:], i] & ~M[v[:-1], i]
        after = v[1:] > (np.flatnonzero(M[:, i])[-1] if M[:, i].any() else T)
        for k in np.flatnonzero(out & after & ((r > 1.0) & (P[v[:-1], i] > 0))):
            log.append((b.names[i], d[v[k + 1]].date(), round(r[k], 2))); Q[v[k + 1]:, i] = np.nan; break
    return Q, log

def run(start, end, thr=.20, member=M, lag=1, cash_at_removal=False, first_only=False, Q=None, cost=.001):
    s, z = d.searchsorted(pd.Timestamp(start)), d.searchsorted(pd.Timestamp(end), "right") - 1
    term = np.full(N, np.nan); last = np.zeros(N, int)
    A = np.where(member, Q, np.nan) if cash_at_removal else Q
    for i in range(N):
        v = np.flatnonzero(~np.isnan(A[:z + 1, i]))
        if len(v): last[i] = v[-1]; term[i] = Q[v[-1], i] * CM[z] / CM[v[-1]]
    with np.errstate(invalid="ignore"): low = b.P0 / HI - 1 <= -thr
    top = b.P0 >= HI
    rows = []
    for i in range(N):
        armed = True
        for t in np.flatnonzero((low[:, i] | top[:, i])[:z + 1]):
            if top[t, i]: armed = True; continue
            if not armed: continue
            armed = False                      # this decline is used up whether or not we could buy
            e = t + lag
            if t < s or not member[t, i] or not TR[t, i] or e > z or not TR[e, i] or not member[e, i] or np.isnan(Q[e, i]) or last[i] <= e: continue
            if t and low[t - 1, i]: continue
            rows.append((i, e, last[i]))
            if first_only: break
    q = pd.DataFrame(rows, columns=["i", "e", "x"])
    q["mult"] = (1 - cost) * term[q.i] / Q[q.e, q.i]
    q["spy"] = (1 - cost) * CM[z] / CM[q.e]
    F = term / np.where(member & TR, Q, np.nan)[np.unique(q.e)]           # every member bought that day
    q["avg_stock"] = (1 - cost) * pd.Series(np.nanmean(F, 1), np.unique(q.e)).loc[q.e].to_numpy()
    q["ticker"] = [b.names[i] for i in q.i]; q["bought"] = d[q.e]; q["last_price"] = d[q.x]; q["alive"] = q.x == z
    return q, z

def irr(q, c, z):
    yrs = (z - q.e.to_numpy()) / 252; lo, hi = -.5, 1.
    for _ in range(80):
        m = (lo + hi) / 2
        if ((1 + m) ** yrs).sum() < q[c].sum(): lo = m
        else: hi = m
    return m

def line(tag, q, z):
    top = q.mult.nlargest(max(1, len(q) // 100)).sum() / q.mult.sum()
    yr = (q.mult - q.avg_stock).groupby(q.bought.dt.year).sum()
    return dict(case=tag, buys=len(q), stocks=q.i.nunique(), end_per_1=q.mult.mean(), spy=q.spy.mean(), avg_stock=q.avg_stock.mean(),
        irr=irr(q, "mult", z), irr_spy=irr(q, "spy", z), irr_avg=irr(q, "avg_stock", z), median=q.mult.median(), med_spy=q.spy.median(),
        beat_spy=(q.mult > q.spy).mean(), beat_avg=(q.mult > q.avg_stock).mean(), lost_money=(q.mult < 1).mean(), lost90=(q.mult < .1).mean(), top1pct=top, years_behind_avg=f"{(yr<0).sum()}/{len(yr)}")

if __name__ == "__main__":
    Q, log = clean(P); print("cashed out before suspicious jump:", len(log), log)
    # booked exit for stocks removed while halted is already in the later trades (SVB, Signature, HealthSouth)
    S, E = "1996-01-01", "2026-12-31"; R = []
    q, z = run(S, E, Q=Q); R.append(line("MAIN", q, z))
    q[["ticker", "bought", "last_price", "alive", "mult", "spy", "avg_stock"]].sort_values("bought").to_csv(f"{b.OUT}/log01_hold_trades.csv", index=False, float_format="%.4f")
    print(q.nlargest(10, "mult")[["ticker", "bought", "mult", "spy"]]); print(q.nsmallest(8, "mult")[["ticker", "bought", "mult", "alive"]])
    print("still trading", q.alive.mean())
    g = q.groupby(q.bought.dt.year)[["mult", "spy", "avg_stock"]].mean(); g["n"] = q.groupby(q.bought.dt.year).size(); print(g.round(2).to_string())
    # luck check: resample purchase years 
    rng = np.random.default_rng(0); y = q.bought.dt.year; G = {k: v for k, v in q.groupby(y)}; ks = list(G)
    for c in ("spy", "avg_stock"):
        sm = np.array([[v.mult.sum(), v[c].sum()] for v in G.values()]); bs = sm[rng.integers(0, len(ks), (20000, len(ks)))].sum(1)
        print("ratio of ending money vs", c, round(sm[:, 0].sum() / sm[:, 1].sum(), 3), "95%", np.quantile(bs[:, 0] / bs[:, 1], [.025, .975]).round(3))
    w = q.sort_values("mult", ascending=False)
    for k in (1, 5, 10): print("drop top", k, "stocks", (lambda v: (v.mult.mean(), v.spy.mean(), v.avg_stock.mean()))(q[~q.ticker.isin(q.groupby("ticker").mult.sum().nlargest(k).index)]))
    R.append(line("no cleaning", *run(S, E, Q=P)))
    R.append(line("cash out to SPY on index removal", *run(S, E, Q=Q, cash_at_removal=True)))
    R.append(line("first dip only", *run(S, E, Q=Q, first_only=True)))
    R.append(line("same-close buy", *run(S, E, Q=Q, lag=0)))
    now = np.repeat(M[-1:], T, 0) & ~np.isnan(P); R.append(line("SURVIVORSHIP today's list", *run(S, E, Q=P, member=now)))
    for th in (.1, .15, .25, .3, .4, .5): R.append(line(f"thr {th}", *run(S, E, thr=th, Q=Q)))
    for a, e in (("1996-01-01", "2005-12-31"), ("2006-01-01", "2015-12-31"), ("2016-01-01", "2025-12-31")):
        qq = q[(q.bought >= a) & (q.bought <= e)]; R.append(line(f"bought {a[:4]}-{e[:4]}", qq, z))
    R.append(line("HOLDOUT 1970-95, held to end 1995", *run("1970-01-01", "1995-12-31", Q=Q)))
    X = pd.DataFrame(R); X.to_csv(f"{b.OUT}/log01_hold_checks.csv", index=False); print(X.round(3).T.to_string())
