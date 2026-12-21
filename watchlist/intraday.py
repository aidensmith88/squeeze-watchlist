"""Market-hours check (every ~15 min): email when a heavily shorted stock is squeezing or starting to.

python -m watchlist.intraday [--no-email]
Uses data/candidates.csv from the evening run and Alpaca snapshots. Remembers sent alerts in state/alerts_<date>.json.
"""
import argparse, json, os, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from . import features as F, sources as S, emailer, report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ET = ZoneInfo('America/New_York')
START_UP, START_PACE = 0.15, 3.0     # "starting": up 15%+ now, volume running at 3x+ a normal day's pace


def run(send=True, force=False):
    now = dt.datetime.now(ET)
    if not force and not S.alpaca_clock().get('is_open'):
        print('Market closed.'); return
    if not os.path.exists(f'{ROOT}/data/candidates.csv'):
        print('No candidate list yet (the evening run creates it).'); return
    c = pd.read_csv(f'{ROOT}/data/candidates.csv')
    snap = S.alpaca_snapshots(c.symbol.tolist())
    feed = snap.attrs.get('feed')
    x = snap.merge(c, on='symbol')
    x = x[x.date == now.date().isoformat()] if not force else x
    open_t = now.replace(hour=9, minute=30, second=0, microsecond=0)
    lag = dt.timedelta(minutes=15 if feed == 'delayed_sip' else 0)
    frac = min(max(((now - lag) - open_t).total_seconds() / (6.5 * 3600), 0.05), 1.0)
    x['up'] = x.high / x.prev_close - 1
    x['now_chg'] = x['last'] / x.prev_close - 1
    x['vol_mult'] = x.volume / x.vol_avg60
    x['pace'] = x.vol_mult / frac
    sq = (x.up >= F.SPIKE_UP) & (x.vol_mult >= F.SPIKE_VOL) & (x.si_pct >= F.SI_MIN_EVENT)
    st = (x.now_chg >= START_UP) & (x.pace >= START_PACE) & ~sq
    x['level'] = np.where(sq, 'squeeze', np.where(st, 'starting', ''))
    hits = x[x.level != ''].copy()
    os.makedirs(f'{ROOT}/state', exist_ok=True)
    sp = f'{ROOT}/state/alerts_{now.date()}.json'
    sent = set(map(tuple, json.load(open(sp)))) if os.path.exists(sp) else set()
    new = hits[[(s, l) not in sent for s, l in zip(hits.symbol, hits.level)]].sort_values('now_chg', ascending=False)
    print(f'{len(x)} quotes ({feed}), {len(hits)} flagged, {len(new)} new')
    if not len(new):
        return
    html = report.alert_html(new, feed, now)
    n_sq = int((new.level == 'squeeze').sum())
    subj = (f'🚨 Squeeze alert: ' if n_sq else '⚠️ Possible squeeze: ') + ', '.join(f'{s} {v:+.0%}' for s, v in zip(new.symbol, new.now_chg))
    emailer.preview(f'{ROOT}/out/alert_{now:%Y-%m-%d_%H%M}.html', html)
    if send:
        emailer.send(subj[:180], html)
        print('Email sent:', subj)
    sent |= set(zip(new.symbol, new.level))
    json.dump(sorted(sent), open(sp, 'w'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-email', action='store_true')
    ap.add_argument('--force', action='store_true', help='run even if the market is closed (testing)')
    a = ap.parse_args()
    run(send=not a.no_email, force=a.force)
