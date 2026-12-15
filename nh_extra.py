"""Where does personalisation help? (1) corrected t-tests of every model vs the popularity baseline on repeated CV,
(2) agreement between models and popularity, (3) accuracy when the model departs from the popular choice,
(4) gain over popularity per age-gender group. Saves nh_extra.json"""
import pickle, json, numpy as np, pandas as pd, warnings, importlib.util, sys
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold
warnings.filterwarnings('ignore')
S = './'
src = open(S + 'nh_experiment.py').read()
helpers = src[:src.index("RES = {'classes'")]        # imports, data load, metric + model helpers only
g = {}; exec(compile(helpers, 'helpers', 'exec'), g)
B = pickle.load(open(S + 'nh_results.pkl', 'rb')); RES = B['RES']
df, y, REL, K, CL = g['df'], g['y'], g['REL'], g['K'], g['CLASSES']
T = g['TIERS']['T3 full profile']; FE = g['feats'](T)
names = ['kNN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression']
out = {}

# (1) repeated CV, every model vs popularity (same folds as main script)
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=7)
sc = {n: [] for n in names + ['popularity']}
for i, (a, b) in enumerate(rcv.split(df, y)):
    for n in names:
        prm = {'clf__' + k: (tuple(v) if isinstance(v, list) else v) for k, v in RES['tuning'][f'T3 full profile|{n}']['params'].items()}
        p = g['make_pipe'](n, T, prm, seed=i).fit(df.iloc[a][FE], y[a])
        sc[n].append(g['metrics'](y[b], p.predict_proba(df.iloc[b][FE]), REL[b]))
    sc['popularity'].append(g['metrics'](y[b], g['popularity_proba'](df.iloc[a], y[a], df.iloc[b]), REL[b]))
n_te = len(df) // 5; n_tr = len(df) - n_te
def ct(x, z):
    d = np.array(x) - np.array(z); J = len(d); v = np.var(d, ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * v); return [float(d.mean()), float(t), float(2 * stats.t.sf(abs(t), J - 1))]
out['vs_popularity'] = {n: {m: ct([f[m] for f in sc[n]], [f[m] for f in sc['popularity']])
                            for m in ['acc', 'f1w', 'f1m', 'bacc', 'hit3', 'ndcg5', 'ndcg10']} for n in names}
print(json.dumps(out['vs_popularity'], indent=0)[:3000])

# (2)-(4) on the held-out test set
tr, te = B['tr'], B['te']; dtr, dte = df.iloc[tr], df.iloc[te]; ytr, yte = y[tr], y[te]
Ppop = g['popularity_proba'](dtr, ytr, dte); pop1 = Ppop.argmax(1)
grp = (g['age_band'](dte.Age) + ' ' + dte.Gender).values
out['agreement'] = {}; out['departures'] = {}; out['groups'] = {}
for n in names + ['balanced|Random Forest']:
    key = n if n.startswith('balanced') else f'T3 full profile|{n}'
    P = B['PROBA'][key]; p1 = P.argmax(1)
    agree = p1 == pop1
    out['agreement'][n] = float(agree.mean())
    dep = ~agree
    out['departures'][n] = {'n': int(dep.sum()), 'model_correct': float((p1[dep] == yte[dep]).mean()) if dep.any() else None,
                            'popular_correct': float((pop1[dep] == yte[dep]).mean()) if dep.any() else None,
                            'model_in_true_set': float((REL[te][dep, p1[dep]] > 0).mean()) if dep.any() else None,
                            'popular_in_true_set': float((REL[te][dep, pop1[dep]] > 0).mean()) if dep.any() else None}
    gg = {}
    for G in sorted(set(grp)):
        m = grp == G
        gg[G] = {'n': int(m.sum()), 'acc_model': float((p1[m] == yte[m]).mean()), 'acc_pop': float((pop1[m] == yte[m]).mean()),
                 'hit3_model': g['hit_at'](yte[m], P[m], 3), 'hit3_pop': g['hit_at'](yte[m], Ppop[m], 3),
                 'popular_choice': CL[int(pop1[m][0])]}
    out['groups'][n] = gg
# share of test participants for whom the true primary workout is the group's popular choice
out['true_is_popular'] = float((pop1 == yte).mean())
# any-relevant hit: top-1 recommendation is something the person does at all
for n in names:
    P = B['PROBA'][f'T3 full profile|{n}']; out.setdefault('top1_in_true_set', {})[n] = float((REL[te][np.arange(len(te)), P.argmax(1)] > 0).mean())
out['top1_in_true_set']['popularity'] = float((REL[te][np.arange(len(te)), pop1] > 0).mean())
json.dump(out, open(S + 'nh_extra.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ['agreement', 'departures', 'true_is_popular', 'top1_in_true_set']}, indent=1))
print(json.dumps(out['groups']['XGBoost'], indent=1)); print(json.dumps(out['groups']['Logistic Regression'], indent=1))
