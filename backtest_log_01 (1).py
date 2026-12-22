"""
Backtest Log 1: buy the dip in S&P 500 stocks
=============================================
RULE (written down before any result was seen)
  Universe  stocks that were in the S&P 500 on that day, not today's list
  Signal    close falls to 20% or more below its highest close of the past 252
            trading days, having been above that line the day before
  Buy       at the NEXT day's close
  Sell      after 252 trading days, or when the stock leaves the index
  Size      $1 per signal, one open position per stock
  Costs     10 basis points per side
MAIN TEST 1996 to 2026.   HOLDOUT 1970 to 1995, run after the main test.

Data: github.com/Johnbrick123/sp500-data (release files: prices.parquet,
membership_intervals.parquet, no_trade_days.csv, exit_gaps.csv)
T-bill rate and pre-1996 index: github.com/SteelCerberus/us-market-data
Usage: python backtest_log_01.py DATA_DIR US_MARKET_DATA_CSV OUT_DIR
"""
import sys, json
import numpy as np, pandas as pd

DATA, UMD, OUT = sys.argv[1:4]
LOOKBACK = 252

# ---------- data ----------
px = pd.read_parquet(f"{DATA}/prices.parquet", columns=["date", "ticker", "adj_close"])
W = px.pivot(index="date", columns="ticker", values="adj_close").loc["1968":]
W.index = pd.DatetimeIndex(W.index)
SPY = W["SPY"].copy()
iv = pd.read_parquet(f"{DATA}/membership_intervals.parquet")
names = sorted(set(iv.ticker) & set(W.columns))
W = W[names]
days = W.index
col = {n: i for i, n in enumerate(names)}
P = W.to_numpy(copy=True)
T, N = P.shape

M = np.zeros((T, N), bool)                      # point-in-time membership
for t, s, e in iv.itertuples(index=False):
    if t in col:
        a = days.searchsorted(pd.Timestamp(s))
        b = T if pd.isna(e) else days.searchsorted(pd.Timestamp(e))
        M[a:b, col[t]] = True
M &= ~np.isnan(P)
TR = ~np.isnan(P)                               # days that really traded
for t, d in pd.read_csv(f"{DATA}/no_trade_days.csv", parse_dates=["date"])[["ticker", "date"]].itertuples(index=False):
    if t in col and d in days:
        TR[days.get_loc(d), col[t]] = False
# Removed while halted (SVB, Signature): a holder got the next real trade
PX = P.copy()
for r in pd.read_csv(f"{DATA}/exit_gaps.csv", parse_dates=["last_member_day"]).itertuples():
    if r.ticker in col:
        PX[days.get_loc(r.last_member_day), col[r.ticker]] *= 1 + r.change
P0 = P                                          # signals never see the patched exit

u = pd.read_csv(UMD, parse_dates=["Date"]).set_index("Date")
rf = (u["Risk Free Return"].reindex(days).ffill().pct_change().fillna(0))
rf[days > u.index[-1]] = u["Risk Free Rate"].iloc[-1] / 100 / 252
idx = u["Adjusted Close"].reindex(days).ffill().pct_change()
mkt = SPY.pct_change(fill_method=None).where(days >= "1996-01-01", idx).fillna(0)

# ---------- benchmark: same stocks, equal weight, monthly rebalance ----------
def equal_weight(member):
    r = np.zeros(T); v = None
    mon = days.to_period("M")
    for t in range(1, T):
        if v is None or mon[t] != mon[t - 1]:
            v = member[t - 1].astype(float)
        ok = (v > 0) & ~np.isnan(PX[t]) & ~np.isnan(P[t - 1])
        # a removed stock is sold at its last member close
        ok &= member[t] | ~member[t - 1]
        base = v[ok].sum()
        if base > 0:
            nv = np.zeros(N); nv[ok] = v[ok] * PX[t, ok] / P[t - 1, ok]
            r[t] = nv.sum() / base - 1; v = nv
    return pd.Series(r, days)

# ---------- signals and trades ----------
def drawdown_from_high(lookback=LOOKBACK):
    hi = W.rolling(lookback, min_periods=lookback).max().to_numpy()
    return P0 / hi - 1

def trades(thr=0.20, hold=252, lag=1, member=M, dd=None, full_hold=False):
    dd = DD if dd is None else dd
    with np.errstate(invalid="ignore"):
        S = member & TR & (dd <= -thr)
        S[1:] &= dd[:-1] > -thr
    S[0] = False
    out = []
    for i in np.flatnonzero(S.any(0)):
        free = 0
        for t in np.flatnonzero(S[:, i]):
            if t < free: continue
            e = t + lag
            while e < T and e <= t + lag + 5 and not TR[e, i]: e += 1
            if e >= T or not TR[e, i] or not member[e, i]: continue
            stop = min(e + hold, T - 1)
            if not full_hold:
                gone = np.flatnonzero(~member[e:stop + 1, i])
                x = e + gone[0] - 1 if len(gone) else stop
            else:
                bad = np.flatnonzero(np.isnan(P[e:stop + 1, i]))
                x = e + bad[0] - 1 if len(bad) else stop
            if x <= e: continue
            out.append((i, t, e, x, x < e + hold and x < T - 1, x == T - 1 and e + hold > T - 1))
            free = x + 1
    return pd.DataFrame(out, columns=["i", "sig", "ent", "ex", "removed", "open"])

def portfolio(tr, cost=0.0010):
    """Buy and hold each $1 stake; return of the pooled fund. No daily rebalancing."""
    val = np.zeros(T); prev = np.zeros(T); inn = np.zeros(T); out = np.zeros(T); n = np.zeros(T, int)
    for i, _, e, x, *_ in tr.itertuples(index=False):
        v = P[e:x + 1, i] / P[e, i]
        v = pd.Series(v).ffill().to_numpy().copy(); v[-1] *= PX[x, i] / P[x, i]
        val[e + 1:x + 1] += v[1:]; prev[e + 1:x + 1] += v[:-1]
        inn[e] += 1; out[x] += v[-1]; n[e + 1:x + 1] += 1
    r = np.where(prev > 0, val / np.where(prev > 0, prev, 1) - 1, rf.to_numpy())
    pool = np.maximum(val - out + inn, 1e-9)
    # money moves twice: sell something, buy something
    c = 2 * cost * np.minimum(inn / pool, 1) + 2 * cost * np.minimum(out / np.maximum(val, 1e-9), 1) * (out > 0)
    return pd.Series((1 + r) * (1 - c) - 1, days), pd.Series(n, days)

# ---------- statistics ----------
def nw(y, X, L):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, L + 1):
        G = Xe[l:].T @ Xe[:-l]; S += (1 - l / (L + 1)) * (G + G.T)
    A = np.linalg.inv(X.T @ X)
    return b, b / np.sqrt(np.diag(A @ S @ A))

def stats(r, a, b):
    r = r[a:b]; f = rf[a:b]; g = (1 + r).cumprod(); yrs = len(r) / 252
    m = (1 + r).resample("ME").prod() - 1; mf = (1 + f).resample("ME").prod() - 1
    dd = g / g.cummax() - 1
    under = (g < g.cummax()).astype(int); run = under.groupby((under == 0).cumsum()).sum().max()
    return dict(cagr=g.iloc[-1] ** (1 / yrs) - 1, vol=m.std() * 12 ** .5,
                sharpe=(m - mf).mean() / (m - mf).std() * 12 ** .5, maxdd=dd.min(),
                underwater_years=run / 252, growth=g.iloc[-1])

def alpha(r, bench, a, b):
    f = lambda s: (1 + s[a:b]).resample("ME").prod() - 1
    mf = f(rf); y = (f(r) - mf).to_numpy(); x = (f(bench) - mf).to_numpy()
    c, t = nw(y, np.column_stack([np.ones(len(x)), x]), 6)
    d, td = nw((f(r) - f(bench)).to_numpy(), np.ones((len(x), 1)), 6)
    return dict(alpha_yr=c[0] * 12, t_alpha=t[0], beta=c[1], excess_yr=d[0] * 12, t_excess=td[0])

def per_trade(tr, a, b, cost=0.0010):
    q = tr[(days[tr.ent] >= a) & (days[tr.ent] <= b) & ~tr.open].copy()
    q["ret"] = [PX[x, i] / P[e, i] * (1 - cost) ** 2 - 1 for i, e, x in q[["i", "ent", "ex"]].to_numpy()]
    q["mkt"] = CM[q.ex] / CM[q.ent] - 1; q["ew"] = CE[q.ex] / CE[q.ent] - 1
    q["entry"] = days[q.ent]; q["exit"] = days[q.ex]; q["ticker"] = [names[i] for i in q.i]
    return q

def clustered(q, against):
    """Dips bunch up in crashes, so average by month first, then test the months."""
    m = (q.ret - q[against]).groupby(q.entry.dt.to_period("M")).mean()
    b, t = nw(m.to_numpy(), np.ones((len(m), 1)), 12)
    return b[0], t[0], len(m)

DD = drawdown_from_high()
EW = equal_weight(M)
CM, CE = (1 + mkt).cumprod().to_numpy(), (1 + EW).cumprod().to_numpy()

if __name__ == "__main__":
    MAIN, HOLD = ("1996-01-01", "2026-12-31"), ("1970-01-01", "1995-12-31")
    R = {}
    base = trades(); r, n = portfolio(base)
    for tag, (a, b) in dict(main=MAIN, holdout=HOLD).items():
        a2 = a if tag == "main" else str(days[base.ent.min()].date())
        q = per_trade(base, a, b)
        R[tag] = dict(strategy=stats(r, a2, b), market=stats(mkt, a2, b), equal_weight=stats(EW, a2, b),
            vs_market=alpha(r, mkt, a2, b), vs_ew=alpha(r, EW, a2, b),
            trades=len(q), win=(q.ret > 0).mean(), mean=q.ret.mean(), median=q.ret.median(),
            mean_mkt=q.mkt.mean(), mean_ew=q.ew.mean(), beat_mkt=(q.ret > q.mkt).mean(), beat_ew=(q.ret > q.ew).mean(),
            lost_half=(q.ret < -.5).mean(), removed=int(q.removed.sum()),
            cl_ew=clustered(q, "ew"), cl_mkt=clustered(q, "mkt"), pos_median=int(n[a2:b].median()), pos_min=int(n[a2:b].min()), start=a2)
        if tag == "main":
            q.assign(signal=days[q.sig])[["ticker", "signal", "entry", "exit", "ret", "mkt", "ew", "removed"]].sort_values("entry").to_csv(f"{OUT}/log01_trades.csv", index=False, float_format="%.4f")
            R["best"] = q.nlargest(5, "ret")[["ticker", "entry", "ret"]].astype(str).values.tolist()
            R["worst"] = q.nsmallest(12, "ret")[["ticker", "entry", "ret"]].astype(str).values.tolist()
            R["years"] = q.groupby(q.entry.dt.year).agg(n=("ret", "size"), ret=("ret", "mean"), ew=("ew", "mean"), mkt=("mkt", "mean")).round(3).reset_index().values.tolist()
    print(json.dumps(R, indent=1, default=float))
    pd.DataFrame(dict(strategy=r, spy=mkt, equal_weight=EW, positions=n))[MAIN[0]:].to_csv(f"{OUT}/log01_daily.csv")

    row = lambda k, tr, a, b, c=.001: (lambda rr, q: dict(case=k, trades=len(q), cagr=stats(rr, a, b)["cagr"], sharpe=stats(rr, a, b)["sharpe"], maxdd=stats(rr, a, b)["maxdd"], **alpha(rr, EW, a, b), trade_vs_ew=(q.ret - q.ew).mean(), t_cl=clustered(q, "ew")[1]))(portfolio(tr, c)[0], per_trade(tr, a, b, c))
    X = [row("base", base, *MAIN)]
    X += [row(f"cost {int(c*1e4)}bp", base, *MAIN, c) for c in (0, .0025, .005)]
    X.append(row("lookahead: buy at signal close", trades(lag=0), *MAIN))
    X.append(row("enter 5 days later", trades(lag=5), *MAIN))
    X.append(row("hold full year even if removed", trades(full_hold=True), *MAIN))
    now = np.repeat(M[-1:], T, 0) & ~np.isnan(P)
    X.append(row("SURVIVORSHIP: today's members only", trades(member=now), *MAIN))
    for k, L in (("20% in 21 days", 21), ("20% in 5 days", 6), ("20% in one day", 2)):
        X.append(row(k, trades(dd=drawdown_from_high(L)), *MAIN))
    for a, b in (("1996-01-01", "2005-12-31"), ("2006-01-01", "2015-12-31"), ("2016-01-01", "2026-12-31")):
        X.append(row(f"{a[:4]}-{b[:4]}", base, a, b))
    ews = equal_weight(now); s1 = stats(ews, *MAIN); print("EW today's members, no rule", s1)
    X = pd.DataFrame(X); print(X.round(4).to_string()); X.to_csv(f"{OUT}/log01_checks.csv", index=False)
    G = pd.DataFrame([dict(thr=th, hold=h, **{k: v for k, v in row("", trades(th, h), *MAIN).items() if k != "case"}) for th in (.1, .15, .2, .25, .3, .4) for h in (21, 63, 126, 252, 504)])
    print(G.round(4).to_string()); G.to_csv(f"{OUT}/log01_grid.csv", index=False)
