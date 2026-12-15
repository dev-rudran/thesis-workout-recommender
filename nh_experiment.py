"""NHANES 1999-2004 workout recommendation benchmark.
Stages: split -> train-only preprocessing -> CV tuning per feature tier -> test evaluation with bootstrap CIs
-> baselines -> McNemar -> repeated CV + corrected t-test -> learning curve -> temporal validation
-> class-balanced variant -> per-class report. Saves nh_results.pkl / nh_results.json"""
import json, pickle, time, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import (StratifiedShuffleSplit, StratifiedKFold, GridSearchCV, RandomizedSearchCV,
                                     RepeatedStratifiedKFold)
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
S = './'
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)

df = pd.read_csv(S + 'nhanes_workout.csv')
rel = pd.read_csv(S + 'nhanes_relevance.csv').set_index('SEQN').loc[df.SEQN]
le = LabelEncoder().fit(df.Workout); CLASSES = list(le.classes_); K = len(CLASSES)
y = le.transform(df.Workout)
REL = rel.reindex(columns=CLASSES, fill_value=0).values        # graded relevance (share of minutes)

NUM_A = ['Age', 'Height_cm', 'Weight_kg', 'BMI']; CAT_A = ['Gender']
NUM_B = ['Daily_activity']; BIN_B = ['Tried_lose_weight']; CAT_B = ['Weight_goal', 'Activity_vs_peers']
BIN_C = ['Arthritis', 'Heart_condition', 'Stroke', 'Asthma', 'Lung_disease', 'Diabetes', 'Hypertension',
         'Joint_pain', 'Neck_pain', 'Low_back_pain', 'Any_limitation', 'Walking_difficulty',
         'Stooping_difficulty', 'Lifting_difficulty']
TIERS = {
    'T1 basic': dict(num=NUM_A, bin=[], cat=CAT_A),
    'T2 +goals/activity': dict(num=NUM_A + NUM_B, bin=BIN_B, cat=CAT_A + CAT_B),
    'T3 full profile': dict(num=NUM_A + NUM_B, bin=BIN_B + BIN_C, cat=CAT_A + CAT_B),
}

def preprocessor(t, kind):
    num = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())])
    binp = SimpleImputer(strategy='most_frequent')
    if kind == 'ohe':
        cat = Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                        ('enc', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    else:
        cat = Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                        ('enc', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))])
    parts = [('num', num, t['num']), ('cat', cat, t['cat'])]
    if t['bin']: parts.append(('bin', binp, t['bin']))
    return ColumnTransformer(parts)

def feats(t): return t['num'] + t['cat'] + t['bin']

# ---------------- metrics ----------------
def ndcg_graded(R, P, k):
    order = np.argsort(-P, axis=1)[:, :k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (np.take_along_axis(R, order, 1) * disc).sum(1)
    idcg = (np.sort(R, 1)[:, ::-1][:, :k] * disc).sum(1)
    return float(np.mean(dcg / idcg))
def hit_at(y, P, k): return float(np.mean((np.argsort(-P, 1)[:, :k] == y[:, None]).any(1)))
def metrics(y, P, R):
    p = P.argmax(1)
    return {'acc': accuracy_score(y, p), 'f1w': f1_score(y, p, average='weighted', zero_division=0),
            'f1m': f1_score(y, p, average='macro', zero_division=0), 'bacc': balanced_accuracy_score(y, p),
            'hit3': hit_at(y, P, 3), 'ndcg5': ndcg_graded(R, P, 5), 'ndcg10': ndcg_graded(R, P, 10)}
def boot_ci(y, P, R, n=1000, seed=0):
    rng = np.random.default_rng(seed); out = {k: [] for k in ['acc', 'f1w', 'f1m', 'hit3', 'ndcg5']}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); m = metrics(y[i], P[i], R[i])
        for k in out: out[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}

# ---------------- models + grids (Table 3.2 ranges) ----------------
def model_specs(seed=42):
    return {
        'kNN': ('ohe', KNeighborsClassifier(), {'clf__n_neighbors': [3, 5, 7, 10, 15, 25, 50],
                                               'clf__metric': ['euclidean', 'manhattan'],
                                               'clf__weights': ['uniform', 'distance']}, 'grid'),
        'Random Forest': ('le', RandomForestClassifier(random_state=seed, n_jobs=1),
                          {'clf__n_estimators': [100, 200, 500], 'clf__max_depth': [10, 20, None],
                           'clf__min_samples_split': [2, 5], 'clf__min_samples_leaf': [1, 5, 10]}, 'random'),
        'XGBoost': ('le', XGBClassifier(objective='multi:softprob', eval_metric='mlogloss', random_state=seed,
                                        n_jobs=1, verbosity=0, tree_method='hist'),
                    {'clf__learning_rate': [0.01, 0.1, 0.3], 'clf__max_depth': [3, 6, 9],
                     'clf__n_estimators': [100, 200], 'clf__subsample': [0.8, 1.0],
                     'clf__colsample_bytree': [0.8, 1.0], 'clf__min_child_weight': [1, 5]}, 'random'),
        'MLP': ('ohe', MLPClassifier(max_iter=500, early_stopping=True, random_state=seed),
                {'clf__hidden_layer_sizes': [(64, 64), (128, 64), (256, 128)],
                 'clf__learning_rate_init': [0.001, 0.01], 'clf__alpha': [0.0001, 0.001, 0.01]}, 'grid'),
        'Logistic Regression': ('ohe', LogisticRegression(max_iter=2000),
                                {'clf__C': [0.01, 0.1, 1, 10]}, 'grid'),
    }

def tune(name, t, Xtr, ytr, seed=42):
    enc, est, grid, kind = model_specs(seed)[name]
    pipe = Pipeline([('pre', preprocessor(t, enc)), ('clf', est)])
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    if kind == 'grid':
        s = GridSearchCV(pipe, grid, cv=cv, scoring='f1_weighted', n_jobs=-1)
    else:
        s = RandomizedSearchCV(pipe, grid, n_iter=20, cv=cv, scoring='f1_weighted', n_jobs=-1, random_state=42)
    s.fit(Xtr, ytr)
    return s

def make_pipe(name, t, params, seed=42):
    enc, est, _, _ = model_specs(seed)[name]
    p = Pipeline([('pre', preprocessor(t, enc)), ('clf', est)])
    p.set_params(**params); return p

# ---------------- popularity baseline ----------------
def age_band(a): return pd.cut(a, [0, 39, 59, 200], labels=['20-39', '40-59', '60+']).astype(str)
def popularity_proba(dtr, ytr, dte):
    g_tr = age_band(dtr.Age) + '|' + dtr.Gender; g_te = age_band(dte.Age) + '|' + dte.Gender
    glob = np.bincount(ytr, minlength=K) / len(ytr); tab = {}
    for g in g_tr.unique():
        c = np.bincount(ytr[(g_tr == g).values], minlength=K); tab[g] = c / c.sum()
    return np.vstack([tab.get(g, glob) for g in g_te])

RES = {'classes': CLASSES, 'n': int(len(df)), 'class_counts': df.Workout.value_counts().to_dict()}

# ---------------- split ----------------
sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=42)
tr, te = next(sss.split(df, y))
dtr, dte, ytr, yte, Rte = df.iloc[tr], df.iloc[te], y[tr], y[te], REL[te]
RES['split'] = {'train': int(len(tr)), 'test': int(len(te))}
log('split', len(tr), len(te))

# ---------------- baselines ----------------
base = {}
for s in ['most_frequent', 'stratified']:
    dm = DummyClassifier(strategy=s, random_state=42).fit(dtr[['Age']], ytr)
    P = dm.predict_proba(dte[['Age']])
    if s == 'most_frequent':   # rank remaining classes by training popularity, not arbitrarily
        P = np.tile(np.bincount(ytr, minlength=K) / len(ytr), (len(dte), 1))
    base[s] = metrics(yte, P, Rte)
Ppop = popularity_proba(dtr, ytr, dte); base['popularity_age_gender'] = metrics(yte, Ppop, Rte)
base['popularity_age_gender']['ci'] = boot_ci(yte, Ppop, Rte)
RES['baselines'] = base; log('baselines', {k: round(v['acc'], 4) for k, v in base.items()})

# ---------------- tuning + test evaluation per tier ----------------
RES['tuning'] = {}; RES['test'] = {}; PROBA = {}; FITTED = {}
FULL = 'T3 full profile'
for tname in [FULL, 'T1 basic', 'T2 +goals/activity']:
    t = TIERS[tname]
    for name in model_specs():
        if tname == FULL:
            s = tune(name, t, dtr[feats(t)], ytr); best = s.best_estimator_
            RES['tuning'][f'{tname}|{name}'] = {'params': {k.replace('clf__', ''): (v if not isinstance(v, tuple) else list(v))
                                                         for k, v in s.best_params_.items()}, 'cv_f1w': float(s.best_score_)}
            cvf = s.best_score_
        else:   # reduced tiers reuse the configuration tuned on the full profile
            prm = {'clf__' + k: (tuple(v) if isinstance(v, list) else v) for k, v in RES['tuning'][f'{FULL}|{name}']['params'].items()}
            best = make_pipe(name, t, prm).fit(dtr[feats(t)], ytr); cvf = float('nan')
        P = best.predict_proba(dte[feats(t)])
        m = metrics(yte, P, Rte); m['ci'] = boot_ci(yte, P, Rte)
        RES['test'][f'{tname}|{name}'] = m; PROBA[f'{tname}|{name}'] = P; FITTED[f'{tname}|{name}'] = best
        log(f'{tname:20s} {name:20s} cvF1={cvf:.4f} acc={m["acc"]:.4f} f1w={m["f1w"]:.4f} '
            f'f1m={m["f1m"]:.4f} hit3={m["hit3"]:.4f} ndcg5={m["ndcg5"]:.4f}')

# ---------------- McNemar on full tier ----------------
full = 'T3 full profile'
names = list(model_specs())
best_name = max(names, key=lambda n: RES['test'][f'{full}|{n}']['f1w'])
RES['best_model'] = best_name
def mcnemar(pa, pb):
    a = (pa == yte); b = (pb == yte); n01 = int(((a) & (~b)).sum()); n10 = int(((~a) & (b)).sum())
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 > 0 else 0.0
    return {'b_only_wrong': n01, 'a_only_wrong': n10, 'chi2': float(stat), 'p': float(stats.chi2.sf(stat, 1))}
pb = PROBA[f'{full}|{best_name}'].argmax(1); RES['mcnemar'] = {}
for n in names:
    if n != best_name: RES['mcnemar'][n] = mcnemar(pb, PROBA[f'{full}|{n}'].argmax(1))
RES['mcnemar']['popularity_age_gender'] = mcnemar(pb, Ppop.argmax(1))
RES['mcnemar']['most_frequent'] = mcnemar(pb, np.full(len(yte), np.bincount(ytr).argmax()))
log('mcnemar', RES['mcnemar'])

# ---------------- repeated CV (5x3) with tuned params + corrected resampled t-test ----------------
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=7)
X_all = df; cvs = {n: [] for n in names + ['popularity_age_gender', 'most_frequent']}
for i, (a, b) in enumerate(rcv.split(df, y)):
    for n in names:
        p = make_pipe(n, TIERS[full], {'clf__' + k: (tuple(v) if isinstance(v, list) else v)
                                       for k, v in RES['tuning'][f'{full}|{n}']['params'].items()}, seed=i)
        p.fit(df.iloc[a][feats(TIERS[full])], y[a]); P = p.predict_proba(df.iloc[b][feats(TIERS[full])])
        cvs[n].append(metrics(y[b], P, REL[b]))
    P = popularity_proba(df.iloc[a], y[a], df.iloc[b]); cvs['popularity_age_gender'].append(metrics(y[b], P, REL[b]))
    P = np.tile(np.bincount(y[a], minlength=K) / len(a), (len(b), 1)); cvs['most_frequent'].append(metrics(y[b], P, REL[b]))
    log('rcv fold', i)
RES['rcv'] = {n: {k: [float(np.mean([f[k] for f in v])), float(np.std([f[k] for f in v], ddof=1))]
                  for k in v[0]} for n, v in cvs.items()}
def corrected_t(x, z, n_tr, n_te):
    d = np.array(x) - np.array(z); J = len(d); var = np.var(d, ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * var) if var > 0 else np.inf
    return {'mean_diff': float(d.mean()), 't': float(t), 'p': float(2 * stats.t.sf(abs(t), J - 1))}
n_te = len(df) // 5; n_tr = len(df) - n_te; RES['corrected_t'] = {}
for metric in ['f1w', 'ndcg5', 'hit3', 'f1m']:
    ref = [f[metric] for f in cvs[best_name]]
    RES['corrected_t'][metric] = {n: corrected_t(ref, [f[metric] for f in cvs[n]], n_tr, n_te)
                                  for n in cvs if n != best_name}
fr = stats.friedmanchisquare(*[[f['f1w'] for f in cvs[n]] for n in names])
RES['friedman_f1w_folds'] = {'stat': float(fr.statistic), 'p': float(fr.pvalue)}
log('rcv done', {n: round(v['f1w'][0], 4) for n, v in RES['rcv'].items()})

# ---------------- learning curve (best + XGB/RF + popularity) ----------------
RES['learning_curve'] = {}
for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
    if frac < 1:
        sub, _ = next(StratifiedShuffleSplit(1, train_size=frac, random_state=3).split(dtr, ytr))
    else: sub = np.arange(len(dtr))
    row = {}
    for n in names:
        p = make_pipe(n, TIERS[full], {'clf__' + k: (tuple(v) if isinstance(v, list) else v)
                                       for k, v in RES['tuning'][f'{full}|{n}']['params'].items()})
        p.fit(dtr.iloc[sub][feats(TIERS[full])], ytr[sub]); P = p.predict_proba(dte[feats(TIERS[full])])
        # classes absent in a small subset: expand probability matrix
        if P.shape[1] < K:
            Q = np.zeros((len(P), K)); Q[:, np.unique(ytr[sub])] = P; P = Q
        row[n] = metrics(yte, P, Rte)
    row['popularity_age_gender'] = metrics(yte, popularity_proba(dtr.iloc[sub], ytr[sub], dte), Rte)
    RES['learning_curve'][str(frac)] = {'n_train': int(len(sub)), **row}
    log('lc', frac, {n: round(v['f1w'], 4) for n, v in row.items()})

# ---------------- temporal validation: train 1999-2002, test 2003-2004 ----------------
tmask = df.Cycle.isin(['1999-2000', '2001-2002']).values
RES['temporal'] = {'n_train': int(tmask.sum()), 'n_test': int((~tmask).sum())}
for n in names:
    p = make_pipe(n, TIERS[full], {'clf__' + k: (tuple(v) if isinstance(v, list) else v)
                                   for k, v in RES['tuning'][f'{full}|{n}']['params'].items()})
    p.fit(df[tmask][feats(TIERS[full])], y[tmask]); P = p.predict_proba(df[~tmask][feats(TIERS[full])])
    RES['temporal'][n] = metrics(y[~tmask], P, REL[~tmask])
RES['temporal']['popularity_age_gender'] = metrics(y[~tmask], popularity_proba(df[tmask], y[tmask], df[~tmask]), REL[~tmask])
log('temporal', {n: round(v['f1w'], 4) for n, v in RES['temporal'].items() if isinstance(v, dict)})

# ---------------- class-balanced variants (RF, XGBoost) ----------------
RES['balanced'] = {}
for n in ['Random Forest', 'XGBoost']:
    prm = {'clf__' + k: (tuple(v) if isinstance(v, list) else v) for k, v in RES['tuning'][f'{full}|{n}']['params'].items()}
    p = make_pipe(n, TIERS[full], prm)
    if n == 'Random Forest':
        p.set_params(clf__class_weight='balanced'); p.fit(dtr[feats(TIERS[full])], ytr)
    else:
        p.fit(dtr[feats(TIERS[full])], ytr, clf__sample_weight=compute_sample_weight('balanced', ytr))
    P = p.predict_proba(dte[feats(TIERS[full])]); RES['balanced'][n] = metrics(yte, P, Rte)
    RES['balanced'][n]['per_class_recall'] = dict(zip(CLASSES, map(float, (confusion_matrix(yte, P.argmax(1), labels=range(K)).diagonal()
                                                                          / np.bincount(yte, minlength=K)))))
    PROBA[f'balanced|{n}'] = P; FITTED[f'balanced|{n}'] = p
log('balanced', {n: (round(v['f1w'], 4), round(v['f1m'], 4), round(v['bacc'], 4)) for n, v in RES['balanced'].items()})

# ---------------- per-class report + confusion for best model ----------------
pbest = PROBA[f'{full}|{best_name}'].argmax(1)
RES['per_class'] = classification_report(yte, pbest, labels=range(K), target_names=CLASSES, output_dict=True, zero_division=0)
RES['confusion'] = confusion_matrix(yte, pbest, labels=range(K)).tolist()
RES['pred_distribution'] = dict(zip(CLASSES, map(int, np.bincount(pbest, minlength=K))))

json.dump(RES, open(S + 'nh_results.json', 'w'), indent=1, default=float)
pickle.dump({'RES': RES, 'PROBA': PROBA, 'FITTED': FITTED, 'tr': tr, 'te': te, 'TIERS': TIERS, 'CLASSES': CLASSES},
            open(S + 'nh_results.pkl', 'wb'))
log('saved')
