"""Build the training panel from CRSP daily + Compustat short interest (WRDS extracts, not in this repo).

Usage: python train/build_train.py RAW_DIR OUT.parquet
RAW_DIR holds dsf_YYYY.parquet (2014-2025), sec_shortint.parquet, ccm_link.parquet, ff_factors_daily.parquet.
Output: candidate stock-days (SI >= 10%, price >= $1, cap <= $5B) with features, and two labels:
  y5      = squeeze event (intraday high +30%, volume 5x, SI >= 15%, cap <= $5B, 20-day cooldown) in the next 1-5 trading days
  tr_ex_t = trade outcome vs market after costs: buy at the close, sell at the close once the stock (after a spike) closes
            15% below that day's high, or closes 25% below its best close since entry, else after 20 days
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv
from watchlist import features as F

R, OUT = sys.argv[1], sys.argv[2]
SI_LAG = 11   # short interest becomes public ~8 business days after the settlement date
H = 20

cols = ['permno', 'date', 'ret', 'prc', 'vol', 'shrout', 'askhi', 'bid', 'ask']
d = pd.concat([pd.read_parquet(f'{R}/dsf_{y}.parquet', columns=cols) for y in range(2014, 2026)], ignore_index=True)
d = d.astype({'permno': 'int32', 'ret': 'float64', 'prc': 'float64', 'vol': 'float64', 'shrout': 'float64',
              'askhi': 'float64', 'bid': 'float64', 'ask': 'float64'})
d['date'] = pd.to_datetime(d.date).astype('datetime64[ns]')
d = d.drop_duplicates(['permno', 'date']).sort_values(['permno', 'date'], ignore_index=True)
d['prc'] = d.prc.abs()
mid = (d.bid + d.ask) / 2
d['hs'] = ((d.ask - d.bid) / (2 * mid)).where((d.bid > 0) & (d.ask > d.bid)).clip(0, 0.1).fillna(0.02)

# short interest -> permno, public SI_LAG days after settlement
si = pd.read_parquet(f'{R}/sec_shortint.parquet', columns=['gvkey', 'iid', 'datadate', 'shortint'])
lk = pd.read_parquet(f'{R}/ccm_link.parquet').dropna(subset=['lpermno'])
lk['linkdt'] = pd.to_datetime(lk.linkdt, errors='coerce')
lk['linkenddt'] = pd.to_datetime(lk.linkenddt.astype(str).replace({'E': '2099-12-31', 'None': '2099-12-31', 'nan': '2099-12-31',
                                 '<NA>': '2099-12-31', 'NaT': '2099-12-31'}), errors='coerce').fillna(pd.Timestamp('2099-12-31'))
si['datadate'] = pd.to_datetime(si.datadate)
si = si.merge(lk, left_on=['gvkey', 'iid'], right_on=['gvkey', 'liid'])
si = si[(si.datadate >= si.linkdt) & (si.datadate <= si.linkenddt)]
si['permno'] = si.lpermno.astype('int32')
si = si[['permno', 'datadate', 'shortint']].dropna().drop_duplicates(['permno', 'datadate']).sort_values(['permno', 'datadate'])
si['shortint_prev'] = si.groupby('permno').shortint.shift(2)
si['avail'] = (si.datadate + pd.Timedelta(days=SI_LAG)).astype('datetime64[ns]')
d = pd.merge_asof(d.sort_values('date'), si[['permno', 'avail', 'shortint', 'shortint_prev']].sort_values('avail'),
                  left_on='date', right_on='avail', by='permno', direction='backward',
                  tolerance=pd.Timedelta(days=45)).drop(columns='avail')

x = pd.DataFrame({'id': d.permno, 'date': d.date, 'close': d.prc, 'high': d.askhi, 'volume': d.vol, 'ret': d.ret,
                  'shares': d.shrout * 1000, 'shortint': d.shortint, 'shortint_prev': d.shortint_prev, 'hs': d.hs})
del d
x = F.compute(x)

# squeeze events with 20-day cooldown
x['t'] = x.date.map(pd.Series(np.arange(x.date.nunique()), index=np.sort(x.date.unique())))
ev_raw = (x.spike > 0) & (x.si_pct >= F.SI_MIN_EVENT) & (x.me_prev <= F.MAX_MCAP) & (x.prev_close >= F.MIN_PRICE)
e = x.loc[ev_raw, ['id', 't']]
keep, last = [], {}
for p, t in zip(e.id.values, e.t.values):
    ok = p not in last or t - last[p] > 20
    keep.append(ok)
    if ok: last[p] = t
x['event'] = 0
x.loc[e.index[np.array(keep, bool)], 'event'] = 1
g = x.groupby('id', sort=False)
x['y5'] = (sum(g.event.shift(-k).fillna(0) for k in range(1, 6)) > 0).astype('int8')
x.loc[x.date > x.date.max() - pd.Timedelta(days=9), 'y5'] = -1      # label not observable yet

# trade outcome (stop-aware), per stock
ff = pd.read_parquet(f'{R}/ff_factors_daily.parquet'); ff['date'] = pd.to_datetime(ff.date).astype('datetime64[ns]')
x = x.merge(pd.DataFrame({'date': ff.date, 'mkt': ff.mktrf.astype(float) + ff.rf.astype(float)}), on='date', how='left')
x['mkt'] = x.mkt.fillna(0)
x = x.sort_values(['id', 'date'], ignore_index=True)
x['spk'] = ((x.up_today >= 0.3) | (x.volratio >= 5)).astype(float)
x['offh'] = x.close_vs_high.fillna(0)
tr = np.full(len(x), np.nan); days = np.full(len(x), np.nan)
start = 0
for _, n in x.groupby('id', sort=False).size().items():
    sl = slice(start, start + n); start += n
    cand_rows = np.where(x.cand.values[sl])[0]
    cand_rows = cand_rows[cand_rows < n - 1]
    if len(cand_rows) == 0: continue
    pad = lambda a, v: np.concatenate([a, np.full(H, v)])
    r = pad(np.nan_to_num(x.ret.values[sl]), 0.0); m = pad(x.mkt.values[sl], 0.0); s = pad(x.spk.values[sl], 0.0)
    o = pad(x.offh.values[sl], 0.0); hs = pad(x.hs.values[sl], 0.02); valid = pad(np.ones(n), 0.0)
    W = lambda a: swv(a, H)[cand_rows + 1]
    R_ = np.cumprod(1 + W(r), axis=1); M_ = np.cumprod(1 + W(m), axis=1)
    spk_cum = (np.cumsum(W(s), axis=1) + s[cand_rows][:, None]) > 0
    cond = ((spk_cum & (W(o) <= -0.15)) | (R_ <= 0.75 * np.maximum.accumulate(np.maximum(R_, 1), axis=1))) & (W(valid) > 0)
    last_ = (W(valid) > 0).sum(axis=1) - 1
    k = np.minimum(np.where(cond.any(axis=1), cond.argmax(axis=1), last_), last_)
    ii = np.arange(len(cand_rows))
    full = last_ >= H - 1
    k_ok = (k < last_) | full            # outcome known (exited, or full 20 days observed)
    val = R_[ii, k] - M_[ii, k] - (hs[cand_rows] + W(hs)[ii, k] + 0.001)
    idx = start - n + cand_rows
    tr[idx[k_ok]] = val[k_ok]; days[idx[k_ok]] = k[k_ok] + 1
x['tr_ex_t'] = tr; x['tr_days'] = days

c = x[x.cand & (x.date >= '2015-04-01')].copy()
c = c[['id', 'date', 'event', 'y5', 'tr_ex_t', 'tr_days', 'me'] + F.FEATURES]
c.to_parquet(OUT, index=False)
print(len(c), 'candidate days; events', int(x.event.sum()), '; y5 rate', round((c.y5 == 1).mean(), 4),
      '; trade mean', round(np.nanmean(c.tr_ex_t), 4))
print(c.groupby(c.date.dt.year).agg(n=('y5', 'size'), pos=('y5', lambda v: (v == 1).sum()), tr=('tr_ex_t', 'mean')).to_string())
