# Squeeze watchlist

Information only: this never places trades.

- **Evening email** (weekdays ~5:30 pm ET): scores every listed stock with short interest of 10%+ of shares
  (price $1+, market cap under $5B) and emails the top 10 with the reasons each is flagged. Stocks that met the squeeze
  rule today are flagged as "squeezing today"; the top 1% by score are marked ⚠️ high risk.
- **Market-hours alerts** (every ~15 min): emails when a stock on the list is squeezing
  (high +30% vs yesterday on 5x normal volume, short interest 15%+) or may be starting to (up 15%+ with volume running 3x+ normal pace).
  Each stock alerts at most once per level per day.

## Model
`train/` rebuilds the models from WRDS data (CRSP daily + Compustat short interest, 2015-2025); only features that can be
computed from free live data are used. `model/model_report.json` holds the 2024-25 out-of-sample test:
AUC 0.85 for "squeeze within 5 trading days"; top 1% of scores squeezed 7.5% of the time vs 0.8% for all candidates.
Buying the top picks still lost money on average in testing (big winners are rare), hence a watchlist, not signals.

## Data
- Short interest: FINRA consolidated short interest API (twice a month, ~1-2 week publication lag)
- Shares outstanding: SEC XBRL frames (cover-page share counts)
- Prices: Alpaca market data (free plan: consolidated tape older than 15 minutes)

## Setup (repo Settings → Secrets and variables → Actions → New repository secret)
| Secret | Value |
|---|---|
| `ALPACA_KEY` / `ALPACA_SECRET` | Alpaca paper API key and secret (read-only use: prices and market clock) |
| `GMAIL_ADDRESS` | the Gmail account that sends the email |
| `GMAIL_APP_PASSWORD` | a Gmail app password (Google Account → Security → 2-Step Verification → App passwords) |
| `EMAIL_TO` | optional: where to send (defaults to `GMAIL_ADDRESS`; comma-separate several) |
| `SEC_USER_AGENT` | optional: "your-name your-email" (SEC asks automated clients to identify themselves) |

Test: Actions tab → "Daily squeeze watchlist" → Run workflow (tick "force" on a weekend).
