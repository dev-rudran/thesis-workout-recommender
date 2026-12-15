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
OUT = './sf_eval2.json'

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


from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, log_loss
R = {}
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, te = next(sss.split(df, y_all)); dtr, dte = df.iloc[tr], df.iloc[te]; ytr, yte = y_all[tr], y_all[te]
FS = {'full': NUM + CAT, 'cold-start': CAT}
for fs, f in FS.items():
    Xo, Xoe, Xl, Xle = prep(dtr, dte, f)
    for n, (clf, enc) in models().items():
        Xtr, Xte = (Xo, Xoe) if enc == 'ohe' else (Xl, Xle)
        clf.fit(Xtr, ytr); P = clf.predict_proba(Xte); p = P.argmax(1)
        rk = np.argmax(np.argsort(-P, 1) == yte[:, None], 1) + 1
        R[f'{fs}|{n}'] = {'acc': accuracy_score(yte, p), 'f1w': f1_score(yte, p, average='weighted'),
            'f1m': f1_score(yte, p, average='macro'), 'bacc': balanced_accuracy_score(yte, p),
            'mcc': matthews_corrcoef(yte, p), 'mrr': float(np.mean(1 / rk)), 'hit3': float(np.mean(rk <= 3)),
            'logloss': log_loss(yte, np.clip(P, 1e-15, 1), labels=range(K))}
        print(fs, n, {k: round(v, 4) for k, v in R[f'{fs}|{n}'].items()})
json.dump(R, open(OUT, 'w'), indent=1, default=float)
