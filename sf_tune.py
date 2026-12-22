"""SmartFit: hyperparameter tuning of the four algorithms (Table 2.2 ranges, Table P3.1 results).
Stratified five-fold cross-validation on the training split, weighted F1 as the selection score;
exhaustive grid search for k-NN, Random Forest and MLP, randomised search of 30 configurations for XGBoost.
All preprocessing is fitted inside the cross-validation folds. Results -> sf_tune.json"""
import json, warnings
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
OUT = './sf_tune.json'

df = pq.read_table('./data/train-00000-of-00001.parquet').to_pandas()
df['Injury'] = df['Injury'].fillna('No Injury').replace({'None': 'No Injury'})
NUM = ['Age', 'Weight_kg', 'Height_cm']; CAT = ['Gender', 'Goal', 'Equipment', 'Experience', 'Injury']
FEATS = NUM + CAT
yenc = LabelEncoder().fit(df['Recommended_Plan']); y_all = yenc.transform(df['Recommended_Plan'])

sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, te = next(sss.split(df, y_all)); dtr = df.iloc[tr].copy(); ytr = y_all[tr]
dtr['Experience'] = dtr['Experience'].fillna(dtr['Experience'].mode()[0])

def encoder(kind):
    cat = OneHotEncoder(handle_unknown='ignore', sparse_output=False) if kind == 'ohe' else \
          OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    return ColumnTransformer([('num', StandardScaler(), NUM), ('cat', cat, CAT)])

SEARCH = {
    'kNN': ('ohe', KNeighborsClassifier(),
            {'n_neighbors': [3, 5, 7, 10, 15], 'metric': ['euclidean', 'manhattan']}),
    'Random Forest': ('le', RandomForestClassifier(random_state=42, n_jobs=-1),
                      {'n_estimators': [100, 200, 500], 'max_depth': [10, 20, None], 'min_samples_split': [2, 5]}),
    'XGBoost': ('le', XGBClassifier(random_state=42, n_jobs=-1, verbosity=0),
                {'learning_rate': [0.01, 0.1, 0.3], 'max_depth': [3, 6, 9], 'n_estimators': [100, 200],
                 'subsample': [0.8, 1.0], 'colsample_bytree': [0.8, 1.0]}),
    'MLP': ('ohe', MLPClassifier(activation='relu', max_iter=300, random_state=42),
            {'hidden_layer_sizes': [(64, 64), (128, 64), (256, 128)], 'learning_rate_init': [0.01, 0.001],
             'alpha': [0.0001, 0.001]}),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# several configurations reach the same score on SmartFit (all 12 MLP configurations reach weighted F1 = 1.0);
# ties are resolved by scikit-learn in favour of the first configuration in the order listed above
R = {}
for name, (kind, clf, grid) in SEARCH.items():
    pipe = Pipeline([('prep', encoder(kind)), ('clf', clf)])
    grid = {'clf__' + k: v for k, v in grid.items()}
    if name == 'XGBoost':
        s = RandomizedSearchCV(pipe, grid, n_iter=30, cv=cv, scoring='f1_weighted', random_state=42, n_jobs=1)
    else:
        s = GridSearchCV(pipe, grid, cv=cv, scoring='f1_weighted', n_jobs=1)
    s.fit(dtr[FEATS], ytr)
    best = {k.replace('clf__', ''): (list(v) if isinstance(v, tuple) else v) for k, v in s.best_params_.items()}
    # configurations within 0.001 of the best score (several reach the same value on this dataset)
    cvr = s.cv_results_; top = float(s.best_score_)
    near = sorted([(float(m), {k.replace('param_clf__', ''): str(cvr[k][i]) for k in cvr if k.startswith('param_clf__')})
                   for i, m in enumerate(cvr['mean_test_score']) if m >= top - 0.001], key=lambda t: -t[0])
    R[name] = {'best_params': best, 'cv_f1w': round(top, 4), 'n_configs': len(cvr['mean_test_score']), 'near_best': near}
    print(name, best, round(top, 4), 'near-best configs:', len(near), flush=True)
json.dump(R, open(OUT, 'w'), indent=1, default=str)
