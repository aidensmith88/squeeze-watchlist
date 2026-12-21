"""Evening run: score heavily shorted stocks and email the watchlist.

python -m watchlist.daily [--force] [--no-email] [--bars-file BARS.parquet]
Env: ALPACA_KEY, ALPACA_SECRET, GMAIL_ADDRESS, GMAIL_APP_PASSWORD, EMAIL_TO (optional), SEC_USER_AGENT (optional).
Writes data/candidates.csv (used by the intraday alert run) and out/daily_YYYY-MM-DD.html.
"""
import argparse, json, os, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from . import features as F, sources as S, emailer, report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ET = ZoneInfo('America/New_York')


def load_models():
    sq = dict(np.load(f'{ROOT}/model/squeeze_model.npz'))
    tr = dict(np.load(f'{ROOT}/model/trade_model.npz'))
    rep = json.load(open(f'{ROOT}/model/model_report.json'))
    return sq, tr, rep


def build_universe(log):
    dates = S.finra_settlement_dates(3)
    si = S.finra_short_interest(dates[0])
    si_old = S.finra_short_interest(dates[-1])[['symbol', 'shortint']].rename(columns={'shortint': 'shortint_prev'})
    u = S.listed_common()
    sh = S.sec_shares_outstanding()
    m = si.merge(u[['symbol']], on='symbol').merge(sh[['symbol', 'shares', 'shares_asof']], on='symbol').merge(si_old, on='symbol', how='left')
    m['si_pct'] = m.shortint / m.shares
    r = m.shortint_prev / m.shortint.where(m.shortint > 0)
    m.loc[(r > 5) | (r < 0.2), 'shortint_prev'] = np.nan     # likely a split between the two reports
    bad = (m.shares <= 0) | (m.si_pct > 1.0)        # shares figure looks wrong (stale after a split, wrong class...)
    log.append(f'Short interest as of {dates[0]} (vs {dates[-1]}); {len(m)} listed stocks with SEC share counts; '
               f'{int(bad.sum())} dropped for implausible share counts.')
    m = m[~bad]
    return m, dates


def adjust_for_splits(uni, si_dates, today, log):
    """Put share counts and short interest on today's split basis (Alpaca bars are split-adjusted to today).
    SEC shares are as of their filing date and FINRA short interest as of its settlement date, so each is scaled
    by the splits with an ex-date after its own date."""
    try:
        start = min(pd.to_datetime(uni.shares_asof).min(), pd.Timestamp(si_dates[-1])).date().isoformat()
        sp = S.alpaca_splits(uni.symbol.tolist(), start, today.isoformat())
    except Exception as e:     # keep going without the adjustment
        log.append(f'Split check failed ({type(e).__name__}); share counts not split-adjusted.')
        return uni
    uni = uni.copy()
    if not len(sp):
        return uni
    sp = sp.drop_duplicates(['symbol', 'ex_date'])
    sp['ex_date'] = pd.to_datetime(sp.ex_date)

    def factor(after):          # product of split ratios with ex-date after the given date(s)
        m = sp.merge(pd.DataFrame({'symbol': uni.symbol, 'since': after}), on='symbol')
        return uni.symbol.map(m[m.ex_date > m.since].groupby('symbol').ratio.prod()).fillna(1.0)

    uni['shares'] = uni.shares * factor(pd.to_datetime(uni.shares_asof).values)
    uni['shortint'] = uni.shortint * factor(pd.Timestamp(si_dates[0]))
    uni['shortint_prev'] = uni.shortint_prev * factor(pd.Timestamp(si_dates[-1]))
    uni['si_pct'] = uni.shortint / uni.shares
    log.append(f'{sp.symbol.nunique()} stocks split since their last filing; share counts and short interest adjusted.')
    return uni[uni.si_pct <= 1.0]


def run(force=False, send=True, bars_file=None):
    now = dt.datetime.now(ET)
    log = []
    if bars_file is None:
        today = now.date().isoformat()
        cal = S.alpaca_calendar((now.date() - dt.timedelta(days=10)).isoformat(), today)
        if today not in cal and not force:
            print('Not a trading day; nothing to do.'); return
    sq, trm, rep = load_models()
    uni, si_dates = build_universe(log)
    if bars_file is None:
        uni = adjust_for_splits(uni, si_dates, now.date(), log)
    pre = uni[uni.si_pct >= F.SI_MIN_CAND]
    if bars_file:
        bars = pd.read_parquet(bars_file)
        bars = bars[bars.symbol.isin(pre.symbol)]
    else:
        bars = S.alpaca_daily_bars(pre.symbol.tolist(), (now.date() - dt.timedelta(days=430)).isoformat())
    last_day = bars.date.max()
    b = bars.merge(pre[['symbol', 'shares', 'shortint', 'shortint_prev']], on='symbol').sort_values(['symbol', 'date'])
    b['ret'] = b.groupby('symbol').close.pct_change()
    xa = F.compute(b.rename(columns={'symbol': 'id'}))
    x = xa[xa.date == last_day]
    # Below ~$10M the SEC share count is usually stale (heavy dilution or splits since the last filing), so the
    # short-interest % is unreliable; such names were rare in training anyway.
    c = x[x.cand & (x.me >= 10)].copy().reset_index(drop=True)
    log.append(f'{len(c)} candidates on {last_day.date()} (short interest >= 10%, price >= $1, market cap $10M-$5B).')
    X = F.matrix(c)
    c['p'] = F.mlp_predict(sq, X)
    c['s'] = F.mlp_predict(trm, X)
    c['p_pct'] = c.p.rank(pct=True); c['s_pct'] = c.s.rank(pct=True)
    cal = rep['calibration']
    edges = np.array(cal['pct_edges']); rates = np.array(cal['squeeze_rate_5d'])
    c['hist_rate'] = rates[np.searchsorted(edges, c.p_pct.values, side='right') - 1]
    c['event_today'] = (c.spike > 0) & (c.si_pct >= F.SI_MIN_EVENT)
    # last spike date per stock in the past 20 days
    rec = xa[(xa.spike > 0) & (xa.date > last_day - pd.Timedelta(days=30))]
    c['last_spike'] = c.id.map(rec.groupby('id').date.max())
    c = c.merge(uni[['symbol', 'name', 'shares_asof']], left_on='id', right_on='symbol', how='left')
    c = c.sort_values('p', ascending=False).reset_index(drop=True)

    os.makedirs(f'{ROOT}/data', exist_ok=True)
    keep = ['symbol', 'name', 'close', 'me', 'si_pct', 'si_chg', 'dtc', 'vol_avg60', 'p', 'p_pct', 'hist_rate', 's_pct', 'ret5', 'ret20']
    out = c[keep].copy(); out.insert(0, 'asof', last_day.date().isoformat())
    out.to_csv(f'{ROOT}/data/candidates.csv', index=False)

    if os.environ.get('MOOMOO_APP_KEY') and os.environ.get('MOOMOO_PRIVATE_KEY'):
        syms = list(c[c.event_today].symbol) + list(c.symbol.head(10))
        try:
            from . import moomoo
            msg = moomoo.sync(syms) if send else 'moomoo sync skipped (test run)'
        except Exception as e:
            msg = f'moomoo watchlist update failed: {e}'
        print(msg); log.append(msg + '.')

    html, subject = report.daily_html(c, rep, si_dates, last_day.date(), log)
    emailer.preview(f'{ROOT}/out/daily_{last_day.date()}.html', html)
    if send:
        emailer.send(subject, html)
        print('Email sent:', subject)
    else:
        print('Preview only:', subject)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-email', action='store_true')
    ap.add_argument('--bars-file')
    a = ap.parse_args()
    run(force=a.force, send=not a.no_email, bars_file=a.bars_file)
