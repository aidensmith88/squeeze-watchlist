"""Feature definitions shared by training (CRSP history) and the live daily run (Alpaca bars + FINRA short interest).

Input: one row per stock-day with columns
    id, date, close, high, volume, ret, shares, shortint, shortint_prev
  close/high   split-adjusted daily close and intraday high
  ret          daily total return (close-to-close)
  shares       shares outstanding
  shortint     latest *published* short interest (shares) as of that day
  shortint_prev short interest about one month (two reports) earlier
Everything in a row is known at that day's close.
"""
import numpy as np
import pandas as pd

# Universe and squeeze-event rule (same as the research study)
SI_MIN_CAND = 0.10       # candidates: short interest >= 10% of shares
SI_MIN_EVENT = 0.15      # a squeeze event needs >= 15%
MAX_MCAP = 5000.0        # $ millions
MIN_PRICE = 1.0
SPIKE_UP = 0.30          # intraday high >= +30% over prior close
SPIKE_VOL = 5.0          # volume >= 5x the prior 60-day average

FEATURES = ['lme', 'lprc', 'ret', 'ret5', 'ret20', 'ret120', 'maxret20', 'vol20', 'volratio', 'volratio5',
            'spikes60', 'spikes200', 'up_today', 'close_vs_high', 'ldvol20', 'si_pct', 'si_chg', 'dtc']


def _roll(g, col, n, fn, minp, shift=0):
    s = g[col]
    if shift:
        return s.transform(lambda x: getattr(x.shift(shift).rolling(n, min_periods=minp), fn)())
    return s.transform(lambda x: getattr(x.rolling(n, min_periods=minp), fn)())


def compute(d: pd.DataFrame) -> pd.DataFrame:
    """Adds raw feature columns plus 'spike', 'me', 'cand' flags. d must be sorted by id, date."""
    d = d.sort_values(['id', 'date'], ignore_index=True)
    g = d.groupby('id', sort=False)
    d['prev_close'] = g.close.shift(1)
    d['me'] = d.close * d.shares / 1e6
    d['me_prev'] = g.me.shift(1)
    d['vol_avg60'] = _roll(g, 'volume', 60, 'mean', 40, shift=1)
    d['up_today'] = d.high / d.prev_close - 1
    d['spike'] = ((d.up_today >= SPIKE_UP) & (d.volume >= SPIKE_VOL * d.vol_avg60)).astype('float32')
    lr = np.log1p(d.ret.fillna(0).clip(-0.99, None))
    d['_lr'] = lr
    g = d.groupby('id', sort=False)
    d['ret5'] = np.expm1(_roll(g, '_lr', 5, 'sum', 3))
    d['ret20'] = np.expm1(_roll(g, '_lr', 20, 'sum', 10))
    d['ret120'] = np.expm1(_roll(g, '_lr', 120, 'sum', 60))
    d['maxret20'] = _roll(g, 'ret', 20, 'max', 10)
    d['vol20'] = _roll(g, 'ret', 20, 'std', 10)
    d['volratio'] = d.volume / d.vol_avg60
    d['volratio5'] = _roll(g, 'volume', 5, 'mean', 3) / d.vol_avg60
    d['spikes60'] = _roll(g, 'spike', 60, 'sum', 1)
    d['spikes200'] = _roll(g, 'spike', 200, 'sum', 1)
    d['close_vs_high'] = (d.close / d.high - 1).where(d.high > 0)
    d['_dv'] = d.close * d.volume
    g = d.groupby('id', sort=False)
    d['ldvol20'] = np.log1p(_roll(g, '_dv', 20, 'mean', 10))
    d['si_pct'] = d.shortint / d.shares
    d['si_chg'] = (d.shortint - d.shortint_prev) / d.shares
    d['dtc'] = (d.shortint / (d.vol_avg60 + 1)).clip(0, 200)
    d['lme'] = np.log(d.me)
    d['lprc'] = np.log(d.close)
    d['cand'] = ((d.si_pct >= SI_MIN_CAND) & (d.close >= MIN_PRICE) & (d.me <= MAX_MCAP)).fillna(False).astype(bool)
    return d.drop(columns=['_lr', '_dv'])


def matrix(c: pd.DataFrame) -> np.ndarray:
    """Model inputs for candidate rows: per-day cross-sectional percentile ranks (centered) + raw short-interest level."""
    X = (c.groupby('date')[FEATURES].rank(pct=True) - 0.5).fillna(0)
    X['si_raw'] = c.si_pct.clip(0, 1).fillna(0)
    return X.values.astype('float32')


def mlp_predict(m, X: np.ndarray) -> np.ndarray:
    """Average forward pass of exported sklearn MLPs (relu hidden layers), one per seed (keys s{j}_W{i}, s{j}_b{i})."""
    preds = []
    for j in range(int(m['n_seeds'])):
        h = X
        k = int(m[f's{j}_n_layers'])
        for i in range(k):
            h = h @ m[f's{j}_W{i}'] + m[f's{j}_b{i}']
            if i < k - 1:
                h = np.maximum(h, 0)
        h = h.ravel()
        if str(m[f's{j}_out']) == 'logistic':
            h = 1 / (1 + np.exp(-h))
        preds.append(h)
    return np.mean(preds, axis=0)
