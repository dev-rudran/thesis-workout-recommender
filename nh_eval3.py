"""Extended evaluation of the NHANES workout recommenders (revision after pre-defence).
Uses the configurations selected in the original tuning (Table P3.6) and evaluates them with an extended,
data-driven metric set on: the held-out test set, 5x3 repeated cross-validation, the temporal split, and an
independent external cycle (NHANES 2005-2006) that was never used during development.
Revision 2 (after the pre-submission review):
  * count-based baselines use add-one (Laplace) smoothing of the group counts, applied to every measure;
  * ties between equal probabilities are broken at random with a fixed seed (a jitter of 1e-9), so that ranking
    and single-label measures are reproducible across machines;
  * the majority baseline is reported in every setting; McNemar, Friedman, learning curve, feature tiers,
    class-weighted variants and departures from the baseline are recomputed with the same rules.
Outputs nh_eval3.json and nh_eval3.pkl"""
import json, pickle, time, warnings, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit, RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef,
                             cohen_kappa_score, roc_auc_score)
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
S = './'
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)

df = pd.read_csv(S + 'nhanes_workout.csv')
rel = pd.read_csv(S + 'nhanes_relevance.csv').set_index('SEQN').loc[df.SEQN]
ext = pd.read_csv(S + 'nhanes_workout_ext.csv')
rel_ext = pd.read_csv(S + 'nhanes_relevance_ext.csv').set_index('SEQN').loc[ext.SEQN]
le = LabelEncoder().fit(df.Workout); CLASSES = list(le.classes_); K = len(CLASSES)
y = le.transform(df.Workout); y_ext = le.transform(ext.Workout)
REL = rel.reindex(columns=CLASSES, fill_value=0).values
REL_EXT = rel_ext.reindex(columns=CLASSES, fill_value=0).values

NUM_A = ['Age', 'Height_cm', 'Weight_kg', 'BMI']; CAT_A = ['Gender']
NUM_B = ['Daily_activity']; BIN_B = ['Tried_lose_weight']; CAT_B = ['Weight_goal', 'Activity_vs_peers']
BIN_C = ['Arthritis', 'Heart_condition', 'Stroke', 'Asthma', 'Lung_disease', 'Diabetes', 'Hypertension',
         'Joint_pain', 'Neck_pain', 'Low_back_pain', 'Any_limitation', 'Walking_difficulty',
         'Stooping_difficulty', 'Lifting_difficulty']
TIERS = {'T1': dict(num=NUM_A, bin=[], cat=CAT_A),
         'T2': dict(num=NUM_A + NUM_B, bin=BIN_B, cat=CAT_A + CAT_B),
         'T3': dict(num=NUM_A + NUM_B, bin=BIN_B + BIN_C, cat=CAT_A + CAT_B)}
def feats(t): return t['num'] + t['cat'] + t['bin']

def preprocessor(t, kind):
    num = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())])
    enc = (OneHotEncoder(handle_unknown='ignore', sparse_output=False) if kind == 'ohe'
           else OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    cat = Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('enc', enc)])
    parts = [('num', num, t['num']), ('cat', cat, t['cat'])]
    if t['bin']: parts.append(('bin', SimpleImputer(strategy='most_frequent'), t['bin']))
    return ColumnTransformer(parts)

# configurations selected by 5-fold CV on the training set (Table P3.6)
def model(name, seed=42):
    return {
        'kNN': ('ohe', KNeighborsClassifier(n_neighbors=10, metric='euclidean', weights='uniform')),
        'Random Forest': ('le', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=2,
                                                       min_samples_leaf=1, random_state=seed, n_jobs=-1)),
        'XGBoost': ('le', XGBClassifier(objective='multi:softprob', eval_metric='mlogloss', learning_rate=0.1,
                                        max_depth=9, n_estimators=100, subsample=1.0, colsample_bytree=1.0,
                                        min_child_weight=5, random_state=seed, n_jobs=2, verbosity=0,
                                        tree_method='hist')),
        'MLP': ('ohe', MLPClassifier(hidden_layer_sizes=(64, 64), learning_rate_init=0.01, alpha=0.0001,
                                     max_iter=500, early_stopping=True, random_state=seed)),
        'Logistic Regression': ('ohe', LogisticRegression(C=10, max_iter=2000)),
    }[name]
NAMES = ['kNN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression']
def pipe(name, t, seed=42):
    enc, est = model(name, seed); return Pipeline([('pre', preprocessor(t, enc)), ('clf', est)])

# ---------------- popularity baseline ----------------
def age_band(a): return pd.cut(a, [0, 39, 59, 200], labels=['20-39', '40-59', '60+']).astype(str)
def popularity_proba(dtr, ytr, dte):
    g_tr = age_band(dtr.Age) + '|' + dtr.Gender; g_te = age_band(dte.Age) + '|' + dte.Gender
    cg = np.bincount(ytr, minlength=K) + 1.0; glob = cg / cg.sum(); tab = {}
    for g in g_tr.unique():
        c = np.bincount(ytr[(g_tr == g).values], minlength=K) + 1.0; tab[g] = c / c.sum()   # add-one smoothing
    return np.vstack([tab.get(g, glob) for g in g_te])
def majority_proba(ytr, n):
    c = np.bincount(ytr, minlength=K) + 1.0; return np.tile(c / c.sum(), (n, 1))

# ---------------- metric set ----------------
_JIT = np.random.default_rng(20261215).random((20000, 11)) * 1e-9
def jit(P):
    """break ties between equal probabilities at random, reproducibly"""
    return P + _JIT[:len(P), :P.shape[1]]
def ranks_of_true(y, P):
    order = np.argsort(-P, axis=1); return np.argmax(order == y[:, None], axis=1) + 1
def ndcg_graded(R, P, k):
    order = np.argsort(-P, axis=1)[:, :k]; disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (np.take_along_axis(R, order, 1) * disc).sum(1); idcg = (np.sort(R, 1)[:, ::-1][:, :k] * disc).sum(1)
    return float(np.mean(dcg / idcg))
def ece(y, P, bins=10):
    conf = P.max(1); pred = P.argmax(1); corr = (pred == y).astype(float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)
def metrics(y, P, R):
    PJ = jit(P); p = PJ.argmax(1); rk = ranks_of_true(y, PJ); Pp = np.clip(P, 1e-15, 1)
    Pp = Pp / Pp.sum(1, keepdims=True); Y = np.eye(K)[y]
    top3 = np.argsort(-PJ, axis=1)[:, :3]
    try: auc = float(roc_auc_score(y, Pp, multi_class='ovr', average='macro', labels=range(K)))
    except ValueError: auc = float('nan')
    return {
        # label-based (single recommendation)
        'acc': accuracy_score(y, p), 'f1w': f1_score(y, p, average='weighted', zero_division=0),
        'f1m': f1_score(y, p, average='macro', zero_division=0), 'bacc': balanced_accuracy_score(y, p),
        'mcc': float(matthews_corrcoef(y, p)), 'kappa': float(cohen_kappa_score(y, p)),
        # ranking (shortlist)
        'hit3': float(np.mean(rk <= 3)), 'hit5': float(np.mean(rk <= 5)), 'mrr': float(np.mean(1 / rk)),
        'ndcg5': ndcg_graded(R, PJ, 5), 'ndcg10': ndcg_graded(R, PJ, 10),
        'anyhit3': float(np.mean((np.take_along_axis(R, top3, 1) > 0).any(1))),
        # probabilistic quality
        'logloss': float(-np.mean(np.log(Pp[np.arange(len(y)), y]))),
        'brier': float(np.mean(((Pp - Y) ** 2).sum(1))), 'ece': ece(y, Pp), 'auc': auc,
        # beyond accuracy
        'cov1': float(len(np.unique(p)) / K), 'cov3': float(len(np.unique(top3)) / K),
    }
KEYS = ['acc', 'f1w', 'f1m', 'bacc', 'mcc', 'kappa', 'hit3', 'hit5', 'mrr', 'ndcg5', 'ndcg10', 'anyhit3',
        'logloss', 'brier', 'ece', 'auc', 'cov1', 'cov3']
def departures(y, P, Ppop, R):
    a, b = jit(P).argmax(1), jit(Ppop).argmax(1); d = a != b
    if not d.any(): return {'share': 0.0}
    return {'share': float(d.mean()), 'n': int(d.sum()), 'model_correct': float((a[d] == y[d]).mean()),
            'pop_correct': float((b[d] == y[d]).mean()),
            'model_done': float((R[d, a[d]] > 0).mean()), 'pop_done': float((R[d, b[d]] > 0).mean())}
def boot(y, P, R, n=500, seed=0):
    rng = np.random.default_rng(seed); out = {k: [] for k in ['acc', 'f1w', 'f1m', 'mcc', 'hit3', 'mrr', 'ndcg5', 'logloss']}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); m = metrics(y[i], P[i], R[i])
        for k in out: out[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}

RES = {'classes': CLASSES, 'n_dev': int(len(df)), 'n_ext': int(len(ext)),
       'ext_class_counts': ext.Workout.value_counts().to_dict()}
FULL = TIERS['T3']

# ---------------- held-out test set (same split as Chapter 4) ----------------
tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(df, y))
dtr, dte, ytr, yte, Rte = df.iloc[tr], df.iloc[te], y[tr], y[te], REL[te]
PRO = {}; RES['test'] = {}
Ppop = popularity_proba(dtr, ytr, dte); PRO['Popularity'] = Ppop
PRO['Majority'] = majority_proba(ytr, len(dte))
for n in ['Majority', 'Popularity']:
    RES['test'][n] = metrics(yte, PRO[n], Rte); RES['test'][n]['ci'] = boot(yte, PRO[n], Rte)
FIT = {}
for n in NAMES:
    p = pipe(n, FULL).fit(dtr[feats(FULL)], ytr); P = p.predict_proba(dte[feats(FULL)]); FIT[n] = p; PRO[n] = P
    m = metrics(yte, P, Rte); m['ci'] = boot(yte, P, Rte); m['depart'] = departures(yte, P, Ppop, Rte)
    RES['test'][n] = m
    log(f'test {n:20s}', {k: round(m[k], 4) for k in ['acc', 'f1w', 'f1m', 'mcc', 'hit3', 'mrr', 'ndcg5', 'logloss', 'ece', 'cov3']})
log('test pop', {k: round(RES['test']['Popularity'][k], 4) for k in KEYS})

# ---------------- repeated cross-validation 5x3 + corrected resampled t-test vs popularity ----------------
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=7)
cvs = {n: [] for n in NAMES + ['Popularity', 'Majority']}
for i, (a, b) in enumerate(rcv.split(df, y)):
    for n in NAMES:
        p = pipe(n, FULL, seed=i).fit(df.iloc[a][feats(FULL)], y[a])
        cvs[n].append(metrics(y[b], p.predict_proba(df.iloc[b][feats(FULL)]), REL[b]))
    cvs['Popularity'].append(metrics(y[b], popularity_proba(df.iloc[a], y[a], df.iloc[b]), REL[b]))
    cvs['Majority'].append(metrics(y[b], majority_proba(y[a], len(b)), REL[b]))
    log('rcv fold', i, round(cvs['XGBoost'][-1]['f1w'], 4), round(cvs['Logistic Regression'][-1]['hit3'], 4))
RES['rcv'] = {n: {k: [float(np.mean([f[k] for f in v])), float(np.std([f[k] for f in v], ddof=1))] for k in KEYS}
              for n, v in cvs.items()}
def corrected_t(x, z, n_tr, n_te):
    d = np.array(x) - np.array(z); J = len(d); var = np.var(d, ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * var) if var > 0 else np.inf
    return {'diff': float(d.mean()), 'p': float(2 * stats.t.sf(abs(t), J - 1))}
n_te = len(df) // 5; n_tr = len(df) - n_te
RES['ttest_vs_pop'] = {n: {k: corrected_t([f[k] for f in cvs[n]], [f[k] for f in cvs['Popularity']], n_tr, n_te)
                           for k in KEYS} for n in NAMES}
# rank of each model per metric (1 = best) for metric-agreement analysis
LOWER = {'logloss', 'brier', 'ece'}
RES['rcv_rank'] = {k: {n: int(r) for n, r in zip(NAMES + ['Popularity'], stats.rankdata(
    [(1 if k in LOWER else -1) * RES['rcv'][n][k][0] for n in NAMES + ['Popularity']], method='min'))} for k in KEYS}
log('rcv done')

# ---------------- temporal validation (train 1999-2002, test 2003-2004) ----------------
tm = df.Cycle.isin(['1999-2000', '2001-2002']).values; RES['temporal'] = {}
Ppt = popularity_proba(df[tm], y[tm], df[~tm])
RES['temporal']['Popularity'] = metrics(y[~tm], Ppt, REL[~tm])
for n in NAMES:
    p = pipe(n, FULL).fit(df[tm][feats(FULL)], y[tm])
    RES['temporal'][n] = metrics(y[~tm], p.predict_proba(df[~tm][feats(FULL)]), REL[~tm])
log('temporal done')

# ---------------- external validation: train on all 1999-2004, test on 2005-2006 ----------------
RES['external'] = {}; PRO_EXT = {}; FIT_ALL = {}
Ppx = popularity_proba(df, y, ext); PRO_EXT['Popularity'] = Ppx
RES['external']['Popularity'] = metrics(y_ext, Ppx, REL_EXT); RES['external']['Popularity']['ci'] = boot(y_ext, Ppx, REL_EXT)
RES['external']['Majority'] = metrics(y_ext, majority_proba(y, len(ext)), REL_EXT)
for tn in ['T1', 'T2', 'T3']:
    for n in NAMES:
        p = pipe(n, TIERS[tn]).fit(df[feats(TIERS[tn])], y); P = p.predict_proba(ext[feats(TIERS[tn])])
        m = metrics(y_ext, P, REL_EXT)
        if tn == 'T3': m['ci'] = boot(y_ext, P, REL_EXT); m['depart'] = departures(y_ext, P, Ppx, REL_EXT)
        RES['external'][f'{tn}|{n}'] = m; PRO_EXT[f'{tn}|{n}'] = P; FIT_ALL[f'{tn}|{n}'] = p
    log('external', tn, {n: (round(RES['external'][f'{tn}|{n}']['f1w'], 4), round(RES['external'][f'{tn}|{n}']['hit3'], 4))
                         for n in NAMES})
log('external pop', {k: round(RES['external']['Popularity'][k], 4) for k in ['acc', 'f1w', 'hit3', 'mrr', 'ndcg5']})


# ---------------- full metric set on the test set for every tier; McNemar; class weights; learning curve ----------------
RES['test_tiers'] = {}
for tn in ['T1', 'T2', 'T3']:
    for n in NAMES:
        P = PRO[n] if tn == 'T3' else pipe(n, TIERS[tn]).fit(dtr[feats(TIERS[tn])], ytr).predict_proba(dte[feats(TIERS[tn])])
        RES['test_tiers'][f'{tn}|{n}'] = metrics(yte, P, Rte)
def mcnemar(pa, pb, y_):
    a = (pa == y_); b = (pb == y_); n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    st = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
    return {'first_only_correct': n01, 'second_only_correct': n10, 'chi2': float(st), 'p': float(stats.chi2.sf(st, 1))}
pred = {n: jit(PRO[n]).argmax(1) for n in NAMES + ['Popularity', 'Majority']}
RES['mcnemar'] = {f'XGBoost vs {n}': mcnemar(pred['XGBoost'], pred[n], yte) for n in pred if n != 'XGBoost'}
RES['mcnemar']['Logistic Regression vs Popularity'] = mcnemar(pred['Logistic Regression'], pred['Popularity'], yte)
fr = stats.friedmanchisquare(*[[f['f1w'] for f in cvs[n]] for n in NAMES])
RES['friedman_f1w'] = {'chi2': float(fr.statistic), 'p': float(fr.pvalue)}
RES['balanced'] = {}
for n in ['Random Forest', 'XGBoost']:
    p = pipe(n, FULL)
    if n == 'Random Forest': p.set_params(clf__class_weight='balanced'); p.fit(dtr[feats(FULL)], ytr)
    else: p.fit(dtr[feats(FULL)], ytr, clf__sample_weight=compute_sample_weight('balanced', ytr))
    RES['balanced'][n] = metrics(yte, p.predict_proba(dte[feats(FULL)]), Rte)
RES['learning_curve'] = {}
for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
    sub = (next(StratifiedShuffleSplit(1, train_size=frac, random_state=3).split(dtr, ytr))[0] if frac < 1 else np.arange(len(dtr)))
    row = {'n_train': int(len(sub))}
    for n in NAMES:
        p = pipe(n, FULL).fit(dtr.iloc[sub][feats(FULL)], ytr[sub]); P = p.predict_proba(dte[feats(FULL)])
        if P.shape[1] < K:
            Q = np.zeros((len(P), K)); Q[:, np.unique(ytr[sub])] = P; P = Q
        row[n] = metrics(yte, P, Rte)
    row['Popularity'] = metrics(yte, popularity_proba(dtr.iloc[sub], ytr[sub], dte), Rte)
    RES['learning_curve'][str(frac)] = row
    log('lc', frac)
RES['temporal']['Majority'] = metrics(y[~tm], majority_proba(y[tm], int((~tm).sum())), REL[~tm])
RES['rcv_folds'] = {n: v for n, v in cvs.items()}
json.dump(RES, open(S + 'nh_eval3.json', 'w'), indent=1, default=float)
pickle.dump({'RES': RES, 'PRO': PRO, 'PRO_EXT': PRO_EXT, 'FIT': FIT, 'FIT_ALL': FIT_ALL, 'tr': tr, 'te': te,
             'yte': yte, 'y_ext': y_ext, 'CLASSES': CLASSES}, open(S + 'nh_eval3.pkl', 'wb'))
log('saved')
