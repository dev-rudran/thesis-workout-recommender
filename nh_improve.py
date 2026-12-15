"""Improvement attempts on NHANES, evaluated on the same repeated CV folds as the main benchmark.
Variants: ranking-oriented XGBoost (tuned on log-loss), logistic regression with interaction features,
soft-voting ensemble, multi-label (one-vs-rest) logistic regression trained on every activity a person does.
Adds two recommendation metrics: any-hit@3 (at least one of the top 3 is an activity the person does) and
precision@3 (share of the top 3 the person does). Saves nh_improve.json"""
import json, pickle, numpy as np, pandas as pd, warnings
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
S = './'
src = open(S + 'nh_experiment.py').read(); g = {}
exec(compile(src[:src.index("RES = {'classes'")], 'helpers', 'exec'), g)
B = pickle.load(open(S + 'nh_results.pkl', 'rb')); RES = B['RES']
df, y, REL, K = g['df'], g['y'], g['REL'], g['K']; T = g['TIERS']['T3 full profile']
DO = (REL > 0).astype(int)                                    # every category the person does
def extra(Rb, P):
    top = np.argsort(-P, 1)[:, :3]; d = np.take_along_axis(Rb > 0, top, 1)
    return {'anyhit3': float(d.any(1).mean()), 'prec3': float(d.mean())}
def evalP(yb, P, Rb): m = g['metrics'](yb, P, Rb); m.update(extra(Rb, P)); return m

# interaction features for logistic regression
def add_inter(X):
    X = X.copy()
    X['AgeBand_Gender'] = g['age_band'](X.Age).values + '_' + X.Gender.astype(str).values
    X['BMI_class'] = pd.cut(X.BMI, [0, 18.5, 25, 30, 200], labels=['under', 'normal', 'over', 'obese']).astype(str)
    return X
T_int = dict(num=T['num'], bin=T['bin'], cat=T['cat'] + ['AgeBand_Gender', 'BMI_class'])
dfi = add_inter(df)

prm = lambda n: {'clf__' + k: (tuple(v) if isinstance(v, list) else v) for k, v in RES['tuning'][f'T3 full profile|{n}']['params'].items()}
tr = B['tr']
# ranking-oriented XGBoost: shallow trees, tuned on log-loss on the main training split
xs = RandomizedSearchCV(Pipeline([('pre', g['preprocessor'](T, 'le')),
                                  ('clf', XGBClassifier(objective='multi:softprob', eval_metric='mlogloss', tree_method='hist',
                                                        n_jobs=1, verbosity=0, random_state=42))]),
                        {'clf__max_depth': [2, 3, 4], 'clf__learning_rate': [0.03, 0.05, 0.1], 'clf__n_estimators': [200, 400],
                         'clf__min_child_weight': [5, 10, 20], 'clf__subsample': [0.8], 'clf__colsample_bytree': [0.8],
                         'clf__reg_lambda': [1, 5]},
                        n_iter=15, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='neg_log_loss', n_jobs=-1, random_state=42)
xs.fit(df.iloc[tr][g['feats'](T)], y[tr]); XR = {k: v for k, v in xs.best_params_.items()}
print('xgb-rank params', XR, xs.best_score_, flush=True)
li = RandomizedSearchCV(Pipeline([('pre', g['preprocessor'](T_int, 'ohe')), ('clf', LogisticRegression(max_iter=3000))]),
                        {'clf__C': [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}, n_iter=7, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        scoring='neg_log_loss', n_jobs=-1, random_state=42)
li.fit(dfi.iloc[tr][g['feats'](T_int)], y[tr]); LI = li.best_params_; print('lr-int', LI, flush=True)
ml = RandomizedSearchCV(Pipeline([('pre', g['preprocessor'](T, 'ohe')), ('clf', LogisticRegression(max_iter=3000))]),
                        {'clf__C': [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}, n_iter=7, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        scoring='neg_log_loss', n_jobs=-1, random_state=42)
ml.fit(df.iloc[tr][g['feats'](T)], y[tr]); LR_LL = ml.best_params_; print('lr logloss-tuned', LR_LL, flush=True)

rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=7)
names = ['Logistic regression (main)', 'XGBoost (main)', 'Random Forest (main)', 'Logistic regression, log-loss tuned',
         'XGBoost, ranking-oriented', 'Logistic regression + interactions', 'Soft-voting ensemble',
         'Multi-label logistic regression', 'Popularity (age x gender)']
sc = {n: [] for n in names}
for i, (a, b) in enumerate(rcv.split(df, y)):
    Xa, Xb = df.iloc[a][g['feats'](T)], df.iloc[b][g['feats'](T)]
    P = {}
    P['Logistic regression (main)'] = g['make_pipe']('Logistic Regression', T, prm('Logistic Regression')).fit(Xa, y[a]).predict_proba(Xb)
    P['XGBoost (main)'] = g['make_pipe']('XGBoost', T, prm('XGBoost'), seed=i).fit(Xa, y[a]).predict_proba(Xb)
    P['Random Forest (main)'] = g['make_pipe']('Random Forest', T, prm('Random Forest'), seed=i).fit(Xa, y[a]).predict_proba(Xb)
    P['Logistic regression, log-loss tuned'] = g['make_pipe']('Logistic Regression', T, LR_LL).fit(Xa, y[a]).predict_proba(Xb)
    xr = Pipeline([('pre', g['preprocessor'](T, 'le')), ('clf', XGBClassifier(objective='multi:softprob', eval_metric='mlogloss',
                   tree_method='hist', n_jobs=-1, verbosity=0, random_state=i))]); xr.set_params(**XR)
    P['XGBoost, ranking-oriented'] = xr.fit(Xa, y[a]).predict_proba(Xb)
    pi = Pipeline([('pre', g['preprocessor'](T_int, 'ohe')), ('clf', LogisticRegression(max_iter=3000))]); pi.set_params(**LI)
    P['Logistic regression + interactions'] = pi.fit(dfi.iloc[a][g['feats'](T_int)], y[a]).predict_proba(dfi.iloc[b][g['feats'](T_int)])
    P['Soft-voting ensemble'] = (P['Logistic regression, log-loss tuned'] + P['XGBoost, ranking-oriented'] + P['Random Forest (main)']) / 3
    mlr = Pipeline([('pre', g['preprocessor'](T, 'ohe')), ('clf', OneVsRestClassifier(LogisticRegression(max_iter=3000, C=LR_LL['clf__C'])))])
    P['Multi-label logistic regression'] = mlr.fit(Xa, DO[a]).predict_proba(Xb)
    P['Popularity (age x gender)'] = g['popularity_proba'](df.iloc[a], y[a], df.iloc[b])
    for n in names: sc[n].append(evalP(y[b], P[n], REL[b]))
    print('fold', i, {n[:14]: round(sc[n][-1]['f1w'], 4) for n in names}, flush=True)
n_te = len(df) // 5; n_tr = len(df) - n_te
def ct(x, z):
    d = np.array(x) - np.array(z); J = len(d); v = np.var(d, ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * v) if v > 0 else 0.0
    return [float(d.mean()), float(2 * stats.t.sf(abs(t), J - 1))]
out = {'params': {'xgb_rank': {k: (v if not isinstance(v, tuple) else list(v)) for k, v in XR.items()}, 'lr_int': LI, 'lr_logloss': LR_LL},
       'rcv': {n: {k: [float(np.mean([f[k] for f in v])), float(np.std([f[k] for f in v], ddof=1))] for k in v[0]} for n, v in sc.items()},
       'vs_popularity': {n: {m: ct([f[m] for f in sc[n]], [f[m] for f in sc['Popularity (age x gender)']]) for m in sc[n][0]} for n in names[:-1]},
       'vs_lr_main': {n: {m: ct([f[m] for f in sc[n]], [f[m] for f in sc['Logistic regression (main)']]) for m in sc[n][0]} for n in names[1:]}}
json.dump(out, open(S + 'nh_improve.json', 'w'), indent=1)
for n in names: print(f'{n:38s}', {k: round(v[0], 4) for k, v in out['rcv'][n].items()})
