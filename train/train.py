"""Train the two models on the panel from build_train.py and export them as plain numpy weights.

Usage: python train/train.py PANEL.parquet MODEL_DIR
  squeeze model : MLP classifier, P(squeeze event in next 5 trading days)
  trade model   : MLP regressor, stop-aware trade outcome vs market after costs
Honest check first: train on data before 2023-11-25, test on 2024-2025. Then refit on everything for live use.
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import roc_auc_score
from watchlist import features as F

P, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
c = pd.read_parquet(P).sort_values(['date', 'id'], ignore_index=True)
X = F.matrix(c)
dt = c.date.values
SEEDS = 3


def fit_clf(tr):
    pos = tr[c.y5.values[tr] == 1]; neg = tr[c.y5.values[tr] == 0]
    ms = []
    for s in range(SEEDS):
        rng = np.random.default_rng(s)
        idx = np.concatenate([pos, rng.choice(neg, min(len(neg), 40 * len(pos)), replace=False)])
        ms.append(MLPClassifier(hidden_layer_sizes=(64, 32, 16), alpha=1e-3, batch_size=256, max_iter=200, early_stopping=True,
                                validation_fraction=0.15, n_iter_no_change=8, random_state=s).fit(X[idx], c.y5.values[idx]))
    return ms


def fit_reg(tr):
    tr = tr[(c.event.values[tr] == 0) & np.isfinite(c.tr_ex_t.values[tr])]
    y = np.clip(c.tr_ex_t.values, -0.5, 1.0)
    ms = []
    for s in range(SEEDS):
        idx = np.random.default_rng(s).choice(tr, min(len(tr), 300000), replace=False)
        ms.append(MLPRegressor(hidden_layer_sizes=(64, 32, 16), alpha=1e-3, batch_size=512, max_iter=100, early_stopping=True,
                               validation_fraction=0.15, n_iter_no_change=5, random_state=s).fit(X[idx], y[idx]))
    return ms


def export(ms, kind):
    m = {}
    for j, mm in enumerate(ms):
        m[f's{j}_n_layers'] = len(mm.coefs_)
        for i, (W, b) in enumerate(zip(mm.coefs_, mm.intercepts_)):
            m[f's{j}_W{i}'] = W.astype('float32'); m[f's{j}_b{i}'] = b.astype('float32')
        m[f's{j}_out'] = 'logistic' if kind == 'clf' else 'identity'
    m['n_seeds'] = len(ms)
    return m


def predict(models, Xs):
    return np.mean([(mm.predict_proba(Xs)[:, 1] if hasattr(mm, 'predict_proba') else mm.predict(Xs)) for mm in models], axis=0)


def day_pct(v, dates):
    return pd.Series(v).groupby(dates).rank(pct=True, ascending=True).values


# ---------- honest test: 2024-2025 ----------
tr = np.where((dt < np.datetime64('2023-11-25')) & (c.y5.values >= 0))[0]
te = np.where(dt >= np.datetime64('2024-01-01'))[0]
clf = fit_clf(tr); reg = fit_reg(tr)
t = c.iloc[te].copy()
t['p'] = predict(clf, X[te]); t['s'] = predict(reg, X[te])
t['p_pct'] = day_pct(t.p.values, t.date.values); t['s_pct'] = day_pct(t.s.values, t.date.values)
lab = t[t.y5 >= 0]
rep = {'test_years': '2024-2025', 'base_rate_5d': float((lab.y5 == 1).mean()),
       'auc_squeeze': float(roc_auc_score(lab.y5 == 1, lab.p)),
       'auc_si_only': float(roc_auc_score(lab.y5 == 1, lab.si_pct))}
lab = lab.assign(rk=lab.groupby('date').p.rank(ascending=False))
for k in (3, 5, 10):
    rep[f'hit_top{k}_per_day'] = float((lab[lab.rk <= k].y5 == 1).mean())
# calibration: daily percentile bucket of the squeeze score -> 5-day squeeze rate
bins = [0, 0.75, 0.90, 0.95, 0.98, 0.99, 1.0001]
lab['bucket'] = pd.cut(lab.p_pct, bins, labels=False, right=False)
cal = lab.groupby('bucket').y5.apply(lambda v: float((v == 1).mean())).reindex(range(len(bins) - 1)).fillna(0).tolist()
rep['calibration'] = {'pct_edges': bins[:-1], 'squeeze_rate_5d': cal}
# trade score check: top 2 / top 5 per day by trade score, and by squeeze score
tt = t[np.isfinite(t.tr_ex_t) & (t.event == 0)].copy()
tt['rs'] = tt.groupby('date').s.rank(ascending=False); tt['rp'] = tt.groupby('date').p.rank(ascending=False)
for col, k in (('rs', 2), ('rs', 5), ('rp', 5), ('rp', 10)):
    sel = tt[tt[col] <= k]
    by = sel.groupby(sel.date.dt.year).tr_ex_t
    rep[f'trade_{col}_top{k}'] = {'mean': float(sel.tr_ex_t.mean()), 'median': float(sel.tr_ex_t.median()),
                                   'by_year_mean': {int(y): float(v) for y, v in by.mean().items()}}
rep['trade_all_candidates_mean'] = float(tt.tr_ex_t.mean())
# trade score buckets for the email (mean / median outcome in test years)
tt['s_pct'] = day_pct(tt.s.values, tt.date.values)
tt['b'] = pd.cut(tt.s_pct, [0, 0.5, 0.9, 0.98, 1.0001], labels=False, right=False)
rep['trade_buckets'] = {'pct_edges': [0, 0.5, 0.9, 0.98],
                        'mean': tt.groupby('b').tr_ex_t.mean().tolist(), 'median': tt.groupby('b').tr_ex_t.median().tolist(),
                        'win_rate': tt.groupby('b').tr_ex_t.apply(lambda v: float((v > 0).mean())).tolist()}
print(json.dumps(rep, indent=1), flush=True)

# ---------- final fit on everything with known labels ----------
tr_all = np.where(c.y5.values >= 0)[0]
clf = fit_clf(tr_all); reg = fit_reg(np.arange(len(c)))
np.savez_compressed(f'{OUT}/squeeze_model.npz', **export(clf, 'clf'))
np.savez_compressed(f'{OUT}/trade_model.npz', **export(reg, 'reg'))
rep['trained_through'] = str(c.date.max().date()); rep['features'] = F.FEATURES + ['si_raw']
json.dump(rep, open(f'{OUT}/model_report.json', 'w'), indent=1)
print('saved models', flush=True)
