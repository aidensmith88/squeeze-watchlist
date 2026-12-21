"""Live data: FINRA short interest, SEC shares outstanding, Nasdaq symbol directory, Alpaca prices (read-only)."""
import io, os, re, time, datetime as dt
import requests
import pandas as pd

UA = {'User-Agent': os.environ.get('SEC_USER_AGENT') or 'squeeze-watchlist personal research script research@example.com'}
ALPACA_DATA = 'https://data.alpaca.markets'
ALPACA_TRADE = 'https://paper-api.alpaca.markets'   # only the market clock/calendar is used (read-only)


def _get(url, **kw):
    for i in range(5):
        try:
            r = requests.get(url, timeout=60, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 + 3 * i); continue
            return r
        except requests.RequestException:
            time.sleep(2 + 3 * i)
    raise RuntimeError(f'GET failed: {url}')


# ---------- FINRA consolidated short interest (twice a month, published ~7 business days after settlement) ----------
FINRA_SI = 'https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest'


def _finra_page(date, offset, limit=5000):
    body = {'limit': limit, 'offset': offset,
            'compareFilters': [{'compareType': 'EQUAL', 'fieldName': 'settlementDate', 'fieldValue': date}]}
    for i in range(5):
        try:
            r = requests.post(FINRA_SI, json=body, headers={'Accept': 'application/json'}, timeout=60)
        except requests.RequestException:
            time.sleep(3 + 3 * i); continue
        if r.status_code == 204:
            return [], 0
        if r.ok:
            return r.json(), int(r.headers.get('record-total', 0))
        time.sleep(3 + 3 * i)
    raise RuntimeError(f'FINRA request failed for {date}')


def finra_settlement_dates(n=3, today=None):
    """Most recent n settlement dates with published data (scans back over weekdays)."""
    day = today or dt.date.today()
    found = []
    for _ in range(150):
        if day.weekday() < 5:
            _, total = _finra_page(day.isoformat(), 0, limit=1)
            if total > 0:
                found.append(day.isoformat())
                if len(found) == n:
                    break
                day -= dt.timedelta(days=9)   # settlement dates are about two weeks apart
                continue
        day -= dt.timedelta(days=1)
    return found


def finra_short_interest(date):
    out, off = [], 0
    while True:
        recs, total = _finra_page(date, off)
        out += recs; off += len(recs)
        if not recs or off >= total:
            break
    df = pd.DataFrame(out)
    df = df[df.marketClassCode != 'OTC']
    df = df.rename(columns={'symbolCode': 'symbol', 'currentShortPositionQuantity': 'shortint',
                            'averageDailyVolumeQuantity': 'finra_adv', 'daysToCoverQuantity': 'finra_dtc',
                            'issueName': 'name', 'stockSplitFlag': 'split_flag'})
    return df[['symbol', 'name', 'shortint', 'finra_adv', 'finra_dtc', 'split_flag']].drop_duplicates('symbol')


# ---------- Nasdaq symbol directory: listed, non-ETF, non-test, common-stock-like ----------
NOT_COMMON = re.compile(r'warrant|right|unit|preferred|depositary|\bnotes?\b|debenture|\btrust\b.*\bfund\b|\bETN\b|'
                        r'%|subordinated|acquisition corp', re.I)


def listed_common():
    parts = []
    for url, sym in (('https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt', 'Symbol'),
                     ('https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt', 'ACT Symbol')):
        t = pd.read_csv(io.StringIO(_get(url).text), sep='|', dtype=str)
        t = t[~t[sym].astype(str).str.startswith('File Creation')]
        t = t[(t.ETF == 'N') & (t['Test Issue'] == 'N')]
        parts.append(pd.DataFrame({'symbol': t[sym], 'sec_name': t['Security Name']}))
    u = pd.concat(parts).drop_duplicates('symbol')
    u = u[~u.sec_name.fillna('').str.contains(NOT_COMMON) & ~u.symbol.str.contains(r'[\.\$\^=]', regex=True)]
    return u


# ---------- SEC: ticker -> CIK, latest shares outstanding (cover page, dei) ----------
def sec_shares_outstanding(quarters_back=6, today=None):
    tk = _get('https://www.sec.gov/files/company_tickers_exchange.json', headers=UA).json()
    m = pd.DataFrame(tk['data'], columns=tk['fields']).rename(columns={'ticker': 'symbol'})
    today = today or dt.date.today()
    y, q = today.year, (today.month - 1) // 3 + 1
    frames = []
    for _ in range(quarters_back):
        r = _get(f'https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json', headers=UA)
        if r.ok:
            frames.append(pd.DataFrame(r.json().get('data', [])))
        time.sleep(0.2)
        q -= 1
        if q == 0:
            y, q = y - 1, 4
    f = pd.concat(frames).sort_values('end').drop_duplicates('cik', keep='last')
    out = m.merge(f[['cik', 'val', 'end']], on='cik', how='inner').rename(columns={'val': 'shares', 'end': 'shares_asof'})
    out['symbol'] = out.symbol.str.replace('-', '.', regex=False)
    return out[['symbol', 'cik', 'name', 'shares', 'shares_asof']]


# ---------- Alpaca (needs ALPACA_KEY / ALPACA_SECRET; free plan = SIP data older than 15 minutes) ----------
def _alpaca_headers():
    return {'APCA-API-KEY-ID': os.environ['ALPACA_KEY'], 'APCA-API-SECRET-KEY': os.environ['ALPACA_SECRET']}


def alpaca_calendar(start, end):
    r = _get(f'{ALPACA_TRADE}/v2/calendar', headers=_alpaca_headers(), params={'start': start, 'end': end})
    r.raise_for_status()
    return [d['date'] for d in r.json()]


def alpaca_clock():
    r = _get(f'{ALPACA_TRADE}/v2/clock', headers=_alpaca_headers())
    r.raise_for_status()
    return r.json()


def alpaca_daily_bars(symbols, start, end=None, feed='sip'):
    """Split/dividend-adjusted daily bars. Returns DataFrame symbol, date, open, high, low, close, volume."""
    end = end or (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=20)).strftime('%Y-%m-%dT%H:%M:%SZ')
    rows = []
    syms = sorted(set(symbols))
    for i in range(0, len(syms), 100):
        params = {'symbols': ','.join(syms[i:i + 100]), 'timeframe': '1Day', 'start': start, 'end': end,
                  'adjustment': 'all', 'feed': feed, 'limit': 10000}
        while True:
            r = _get(f'{ALPACA_DATA}/v2/stocks/bars', headers=_alpaca_headers(), params=params)
            r.raise_for_status()
            js = r.json()
            for s, bars in (js.get('bars') or {}).items():
                for b in bars:
                    rows.append((s, b['t'][:10], b['o'], b['h'], b['l'], b['c'], b['v']))
            if not js.get('next_page_token'):
                break
            params['page_token'] = js['next_page_token']
    df = pd.DataFrame(rows, columns=['symbol', 'date', 'open', 'high', 'low', 'close', 'volume'])
    df['date'] = pd.to_datetime(df.date)
    return df


def alpaca_snapshots(symbols):
    """Latest daily bar + previous close per symbol. Tries 15-min delayed SIP first, then real-time IEX."""
    out = {}
    syms = sorted(set(symbols))
    feed_used = None
    for feed in ('delayed_sip', 'iex'):
        out.clear(); ok = True
        for i in range(0, len(syms), 200):
            r = _get(f'{ALPACA_DATA}/v2/stocks/snapshots', headers=_alpaca_headers(),
                     params={'symbols': ','.join(syms[i:i + 200]), 'feed': feed})
            if not r.ok:
                ok = False; break
            out.update(r.json())
        if ok:
            feed_used = feed; break
    rows = []
    for s, v in out.items():
        if not v or not v.get('dailyBar') or not v.get('prevDailyBar'):
            continue
        d, p = v['dailyBar'], v['prevDailyBar']
        last = (v.get('latestTrade') or {}).get('p') or d['c']
        rows.append((s, d['t'][:10], p['c'], d['o'], d['h'], last, d['v']))
    df = pd.DataFrame(rows, columns=['symbol', 'date', 'prev_close', 'open', 'high', 'last', 'volume'])
    df.attrs['feed'] = feed_used
    return df


def alpaca_splits(symbols, start, end):
    """Forward and reverse splits with ex-date in [start, end]. Returns DataFrame symbol, ex_date, ratio (new shares per old share)."""
    rows = []
    syms = sorted(set(symbols))
    for i in range(0, len(syms), 200):
        params = {'symbols': ','.join(syms[i:i + 200]), 'types': 'forward_split,reverse_split',
                  'start': start, 'end': end, 'limit': 1000}
        while True:
            r = _get(f'{ALPACA_DATA}/v1/corporate-actions', headers=_alpaca_headers(), params=params)
            r.raise_for_status()
            js = r.json()
            ca = js.get('corporate_actions') or {}
            for kind in ('forward_splits', 'reverse_splits'):
                for s in ca.get(kind) or []:
                    if s.get('old_rate') and s.get('new_rate'):
                        rows.append((s['symbol'], s['ex_date'], float(s['new_rate']) / float(s['old_rate'])))
            if not js.get('next_page_token'):
                break
            params['page_token'] = js['next_page_token']
    return pd.DataFrame(rows, columns=['symbol', 'ex_date', 'ratio'])
