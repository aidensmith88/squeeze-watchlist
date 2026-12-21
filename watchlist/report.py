"""HTML for the daily watchlist and intraday alert emails."""
import html as H
import numpy as np, pandas as pd

CSS = ('body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#1a1a1a;max-width:900px}'
       'table{border-collapse:collapse;font-size:13px;width:100%}th,td{padding:5px 7px;border-bottom:1px solid #e5e5e5;text-align:right}'
       'th{background:#f6f6f6;font-weight:600}td.l,th.l{text-align:left}h2{font-size:17px;margin:22px 0 6px}'
       '.note{color:#555;font-size:12px;line-height:1.5}.box{background:#fff7e6;border:1px solid #f0c36d;padding:8px 10px;font-size:13px;margin:8px 0}'
       '.alert{background:#fdecea;border:1px solid #e57373;padding:8px 10px;font-size:13px;margin:8px 0}')


def pct(v, d=0, sign=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '–'
    return f'{v * 100:+.{d}f}%' if sign else f'{v * 100:.{d}f}%'


def money(v):
    if not np.isfinite(v): return '–'
    return f'${v / 1000:.1f}B' if v >= 1000 else f'${v:.0f}M'


def link(sym):
    return f'<a href="https://finance.yahoo.com/quote/{H.escape(sym)}">{H.escape(sym)}</a>'


def reasons(r):
    out = []
    out.append(f'short interest {r.si_pct * 100:.0f}% of shares')
    if r.dtc >= 5: out.append(f'{r.dtc:.0f} days to cover')
    if np.isfinite(r.si_chg) and abs(r.si_chg) >= 0.03: out.append(f'short interest {"up" if r.si_chg > 0 else "down"} {abs(r.si_chg) * 100:.0f} pts in a month')
    if np.isfinite(r.volratio) and r.volratio >= 2: out.append(f'volume {r.volratio:.1f}x normal today')
    elif np.isfinite(r.volratio5) and r.volratio5 >= 2: out.append(f'volume {r.volratio5:.1f}x normal this week')
    if isinstance(r.last_spike, pd.Timestamp): out.append(f'spiked on {r.last_spike:%b %d}')
    if np.isfinite(r.ret5) and abs(r.ret5) >= 0.15: out.append(f'{pct(r.ret5, 0, True)} in 5 days')
    if np.isfinite(r.ret120) and r.ret120 <= -0.4: out.append(f'{pct(r.ret120, 0, True)} over 6 months')
    if r.me < 300: out.append('small cap')
    return '; '.join(out)


def table(rows, cols):
    h = '<table><tr>' + ''.join(f'<th class="{"l" if l else ""}">{n}</th>' for n, _, l in cols) + '</tr>'
    for _, r in rows.iterrows():
        h += '<tr>' + ''.join(f'<td class="{"l" if l else ""}">{f(r)}</td>' for _, f, l in cols) + '</tr>'
    return h + '</table>'


WATCH_COLS = [
    ('#', lambda r: str(r.name + 1), False),
    ('Ticker', lambda r: link(r.symbol) + (' ⚠️' if r.get('p_pct', 0) >= 0.99 else ''), True),
    ('Company', lambda r: H.escape(str(r['name'])[:28]), True),
    ('Price', lambda r: f'${r.close:,.2f}', False),
    ('Mkt cap', lambda r: money(r.me), False),
    ('Short % shares', lambda r: pct(r.si_pct), False),
    ('Days to cover', lambda r: f'{r.dtc:.1f}', False),
    ('5d / 20d', lambda r: f'{pct(r.ret5, 0, True)} / {pct(r.ret20, 0, True)}', False),
    ('Squeeze odds (5d)', lambda r: f'<b>{pct(r.hist_rate, 1)}</b>', False),
    ('Why flagged', lambda r: H.escape(reasons(r)), True),
]


def daily_html(c, rep, si_dates, day, log):
    base = rep['base_rate_5d']
    top = c.head(10).reset_index(drop=True)
    today = c[c.event_today].reset_index(drop=True)
    hot = c[(c.p_pct >= 0.99) & ~c.event_today].reset_index(drop=True)
    b = []
    b.append(f'<h1 style="font-size:20px">Squeeze watchlist · {day:%a %b %d, %Y}</h1>')
    b.append('<div class="box"><b>Information only, not buy signals.</b> In testing most flagged stocks drifted lower and a few big '
             'winners carried the average. If you trade one, size small and use a stop (a 25% trailing stop on closing prices cut '
             'the big losses in testing). Nothing here places trades.</div>')
    if len(today):
        b.append('<h2>🚨 Squeezing today</h2><div class="alert">These met the squeeze rule today: intraday high at least 30% above '
                 'yesterday\'s close on 5x normal volume, with short interest of 15% or more.</div>')
        b.append(table(today, WATCH_COLS[1:4] + [('Day high vs prior close', lambda r: pct(r.up_today, 0, True), False),
                                                  ('Volume vs normal', lambda r: f'{r.volratio:.1f}x', False)] + WATCH_COLS[5:7]))
    if len(hot):
        b.append(f'<div class="alert">⚠️ <b>High squeeze risk</b> (top 1% of today\'s scores): {", ".join(hot.symbol)}. In 2024-25 '
                 f'testing, {pct(rep["calibration"]["squeeze_rate_5d"][-1], 1)} of stocks at this level squeezed within 5 trading days, '
                 f'versus {pct(base, 1)} for heavily shorted stocks overall.</div>')
    b.append('<h2>Top 10 watchlist</h2>')
    b.append(table(top, WATCH_COLS))
    tp = rep['trade_rp_top5']
    b.append('<p class="note"><b>Squeeze odds</b>: share of stocks with a similar score (same percentile band) that had a squeeze '
             f'(intraday +30% on 5x volume) within 5 trading days in 2024-25 out-of-sample testing. Base rate for all '
             f'candidates: {pct(base, 2)}. The model spots squeezes well, but <b>buying its top 5 each day still lost money</b> in '
             f'2024-25: {pct(tp["mean"], 1, True)} vs the market per trade on average, median {pct(tp["median"], 0, True)} '
             '(with a fade exit, 25% trailing stop, or 20-day hold). The winners are big but rare.</p>')
    b.append('<p class="note"><b>Data</b>: short interest from FINRA (settlement ' + H.escape(si_dates[0]) +
             ', published with a 1-2 week lag), share counts from SEC filings, prices from Alpaca (consolidated tape). ' +
             H.escape(' '.join(log)) + '</p>')
    subj = f'Squeeze watchlist {day:%b %d}: ' + ', '.join(top.symbol.head(5))
    if len(today): subj = f'🚨 {len(today)} squeezing · ' + subj
    elif len(hot): subj = f'⚠️ {len(hot)} high-risk · ' + subj
    return f'<html><head><style>{CSS}</style></head><body>' + '\n'.join(b) + '</body></html>', subj


def alert_html(rows, feed, now):
    b = [f'<h1 style="font-size:19px">Squeeze alert · {now:%b %d %I:%M %p} ET</h1>']
    lvl = {'squeeze': '🚨 Squeeze underway (rule met: high +30% vs yesterday, 5x normal volume, short interest ≥ 15%)',
           'starting': '⚠️ Possible squeeze starting (up 15%+ on heavy volume)'}
    for k in ('squeeze', 'starting'):
        r = rows[rows.level == k].reset_index(drop=True)
        if not len(r): continue
        b.append(f'<h2>{lvl[k]}</h2>')
        b.append(table(r, [('Ticker', lambda x: link(x.symbol), True), ('Company', lambda x: H.escape(str(x['name'])[:28]), True),
                           ('Last', lambda x: f'${x["last"]:,.2f}', False), ('Now vs prior close', lambda x: pct(x.now_chg, 0, True), False),
                           ('Day high', lambda x: pct(x.up, 0, True), False), ('Volume vs normal day', lambda x: f'{x.vol_mult:.1f}x', False),
                           ('Short % shares', lambda x: pct(x.si_pct), False), ('Days to cover', lambda x: f'{x.dtc:.1f}', False),
                           ('Model squeeze odds', lambda x: pct(x.hist_rate, 1), False)]))
    delay = 'delayed about 15 minutes' if feed == 'delayed_sip' else 'from the IEX exchange only (partial volume)'
    b.append(f'<p class="note">Prices are {delay}. Each stock alerts at most once per level per day. Information only: '
             'squeezes often reverse fast; if you trade, use a stop.</p>')
    return f'<html><head><style>{CSS}</style></head><body>' + '\n'.join(b) + '</body></html>'
