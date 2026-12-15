"""SmartFit: validity checks, label-noise robustness and unseen-profile generalisation.
All preprocessing is fitted on the training split only. Results -> sf_robustness.json"""
import json, time, warnings
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.model_selection import StratifiedShuffleSplit, GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
OUT = './sf_robustness.json'

df = pq.read_table('./data/train-00000-of-00001.parquet').to_pandas()
df['Injury'] = df['Injury'].fillna('No Injury').replace({'None': 'No Injury'})
NUM = ['Age', 'Weight_kg', 'Height_cm']; CAT = ['Gender', 'Goal', 'Equipment', 'Experience', 'Injury']
yenc = LabelEncoder().fit(df['Recommended_Plan']); y_all = yenc.transform(df['Recommended_Plan'])
K = len(yenc.classes_)

def ndcg(y, P, k):
    top = np.argsort(-P, axis=1)[:, :k]; hit = top == y[:, None]
    r = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    return float(np.mean(np.where(r > 0, 1 / np.log2(r + 1), 0.0)))

def prep(dtr, dte, feats):
    dtr, dte = dtr.copy(), dte.copy()
    m = dtr['Experience'].mode()[0]
    dtr['Experience'] = dtr['Experience'].fillna(m); dte['Experience'] = dte['Experience'].fillna(m)
    num = [f for f in feats if f in NUM]; cat = [f for f in feats if f in CAT]
    tr_ohe = [('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)]
    tr_le = [('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat)]
    if num:
        tr_ohe.insert(0, ('num', StandardScaler(), num)); tr_le.insert(0, ('num', StandardScaler(), num))
    ohe, le = ColumnTransformer(tr_ohe), ColumnTransformer(tr_le)
    return (ohe.fit_transform(dtr[feats]), ohe.transform(dte[feats]),
            le.fit_transform(dtr[feats]), le.transform(dte[feats]))

def models(seed=42):
    return {
        'kNN': (KNeighborsClassifier(n_neighbors=10, metric='manhattan'), 'ohe'),
        'Random Forest': (RandomForestClassifier(n_estimators=500, max_depth=None, min_samples_split=5,
                                                 random_state=seed, n_jobs=-1), 'le'),
        'XGBoost': (XGBClassifier(learning_rate=0.3, max_depth=6, n_estimators=100, subsample=0.8,
                                  colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbosity=0), 'le'),
        'MLP': (MLPClassifier(hidden_layer_sizes=(64, 64), learning_rate_init=0.01, alpha=0.0001,
                              activation='relu', max_iter=300, random_state=seed), 'ohe'),
    }

def fit_eval(clf, Xtr, ytr, Xte, yte, yte_clean=None):
    # XGBoost needs contiguous labels 0..K-1 present in training; remap if a class is absent
    present = np.unique(ytr); remap = {c: i for i, c in enumerate(present)}
    ytr_m = np.array([remap[c] for c in ytr])
    clf.fit(Xtr, ytr_m)
    P_small = clf.predict_proba(Xte); P = np.zeros((len(Xte), K)); P[:, present] = P_small
    pred = P.argmax(1)
    res = {'acc': accuracy_score(yte, pred), 'f1w': f1_score(yte, pred, average='weighted', zero_division=0),
           'ndcg5': ndcg(yte, P, 5), 'ndcg10': ndcg(yte, P, 10)}
    if yte_clean is not None:
        res['acc_clean'] = accuracy_score(yte_clean, pred)
        res['f1w_clean'] = f1_score(yte_clean, pred, average='weighted', zero_division=0)
    return res

R = {}
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, te = next(sss.split(df, y_all)); dtr, dte = df.iloc[tr], df.iloc[te]; ytr, yte = y_all[tr], y_all[te]
FS = {'full': NUM + CAT, 'cold-start': CAT}
X = {fs: prep(dtr, dte, f) for fs, f in FS.items()}

# ---------- 1. Determinism and overlap ----------
full = df.copy(); full['Experience'] = full['Experience'].fillna(dtr['Experience'].mode()[0])
d = {}
for name, keys in {'all5': CAT, 'goal_equip_injury': ['Goal', 'Equipment', 'Injury'],
                   'goal_equip': ['Goal', 'Equipment'], 'goal_injury': ['Goal', 'Injury'],
                   'equip_injury': ['Equipment', 'Injury']}.items():
    g = full.groupby(keys)['Recommended_Plan'].nunique()
    # best achievable accuracy using only these keys = share of records matching the modal plan of their group
    modal = full.groupby(keys)['Recommended_Plan'].agg(lambda s: s.value_counts().iloc[0]).sum() / len(full)
    d[name] = {'groups': int(len(g)), 'ambiguous_groups': int((g > 1).sum()), 'max_acc_lookup': float(modal)}
trk = set(map(tuple, dtr[CAT].fillna('NA').values))
d['test_profile_seen_in_train'] = float(np.mean([tuple(r) in trk for r in dte[CAT].fillna('NA').values]))
trk3 = set(map(tuple, dtr[['Goal', 'Equipment', 'Injury']].values))
d['test_gei_seen_in_train'] = float(np.mean([tuple(r) in trk3 for r in dte[['Goal', 'Equipment', 'Injury']].values]))
R['determinism'] = d; print('determinism', d)

# ---------- 2. Single tree complexity ----------
Xtr_le, Xte_le = X['full'][2], X['full'][3]
st = {}
for depth in [2, 4, 6, 8, 10, 12, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(Xtr_le, ytr)
    st[str(depth)] = {'acc': accuracy_score(yte, t.predict(Xte_le)), 'leaves': int(t.get_n_leaves())}
t = DecisionTreeClassifier(random_state=42).fit(X['cold-start'][2], ytr)
st['cold_none'] = {'acc': accuracy_score(yte, t.predict(X['cold-start'][3])), 'leaves': int(t.get_n_leaves())}
R['single_tree'] = st; print('single tree', st)

# ---------- 3. Baselines ----------
b = {}
for s in ['most_frequent', 'stratified', 'uniform']:
    dm = DummyClassifier(strategy=s, random_state=42).fit(Xtr_le, ytr)
    p = dm.predict(Xte_le); P = dm.predict_proba(Xte_le)
    b[s] = {'acc': accuracy_score(yte, p), 'f1w': f1_score(yte, p, average='weighted', zero_division=0),
            'ndcg5': ndcg(yte, P, 5), 'ndcg10': ndcg(yte, P, 10)}
R['baselines'] = b; print('baselines', b)

# ---------- 4. Permutation test (5 shuffles, all models, full features) ----------
perm = {}
for name, (clf, enc) in models().items():
    accs = []
    for s in range(5):
        yp = np.random.default_rng(100 + s).permutation(ytr)
        Xa, Xb = (X['full'][0], X['full'][1]) if enc == 'ohe' else (X['full'][2], X['full'][3])
        accs.append(fit_eval(models(s)[name][0], Xa, yp, Xb, yte)['acc'])
    perm[name] = {'mean': float(np.mean(accs)), 'std': float(np.std(accs)), 'runs': accs}
    print('perm', name, perm[name]['mean'])
R['permutation'] = perm

# ---------- 5. Label noise ----------
def flip(y, rate, seed):
    r = np.random.default_rng(seed); y = y.copy(); m = r.random(len(y)) < rate
    y[m] = (y[m] + r.integers(1, K, m.sum())) % K; return y
noise = {}
for fs in FS:
    for rate in [0.0, 0.05, 0.10, 0.20, 0.30]:
        for name in models():
            runs = []
            for s in range(5 if rate > 0 else 1):
                ytrn, yten = flip(ytr, rate, 1000 + s), flip(yte, rate, 2000 + s)
                clf, enc = models(s)[name]
                Xa, Xb = (X[fs][0], X[fs][1]) if enc == 'ohe' else (X[fs][2], X[fs][3])
                runs.append(fit_eval(clf, Xa, ytrn, Xb, yten, yte_clean=yte))
            agg = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in runs[0]}
            noise[f'{fs}|{rate}|{name}'] = agg
            print(f'noise {fs} {rate:.2f} {name:14s} acc={agg["acc"][0]:.4f}±{agg["acc"][1]:.4f} '
                  f'f1={agg["f1w"][0]:.4f} clean={agg["acc_clean"][0]:.4f}', flush=True)
R['noise'] = noise

# ---------- 6. Unseen-profile generalisation (group split) ----------
gen = {}
for gname, keys in {'unseen_full_profile': CAT, 'unseen_goal_equip_injury': ['Goal', 'Equipment', 'Injury']}.items():
    groups = df[keys].fillna('NA').astype(str).agg('|'.join, axis=1).values
    gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    per = {n: [] for n in models()}
    for i, (gtr, gte) in enumerate(gss.split(df, y_all, groups)):
        Xs = {fs: prep(df.iloc[gtr], df.iloc[gte], f) for fs, f in FS.items()}
        for name in models():
            clf, enc = models(i)[name]
            Xa, Xb = (Xs['cold-start'][0], Xs['cold-start'][1]) if enc == 'ohe' else (Xs['cold-start'][2], Xs['cold-start'][3])
            per[name].append(fit_eval(clf, Xa, y_all[gtr], Xb, y_all[gte]))
    gen[gname] = {n: {k: [float(np.mean([r[k] for r in v])), float(np.std([r[k] for r in v]))] for k in v[0]}
                  for n, v in per.items()}
    for n in gen[gname]:
        print('gen', gname, n, gen[gname][n]['acc'], gen[gname][n]['f1w'], flush=True)
R['generalisation'] = gen

json.dump(R, open(OUT, 'w'), indent=1)
print('saved', OUT)
