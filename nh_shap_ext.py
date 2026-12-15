"""External check of the explanations: do the same features drive the recommendations on NHANES 2005-2006?
(a) the development XGBoost model explained on the external users, (b) an XGBoost model retrained only on the
external cycle, (c) logistic regression with exact linear SHAP on both. Pain items are excluded everywhere
because NHANES 2005-2006 did not collect them. Output: nh_shap_ext.json"""
import json, numpy as np, pandas as pd, shap, warnings
from scipy.stats import spearmanr
import sys; sys.argv = ['x']
warnings.filterwarnings('ignore')
exec(open('./code/nh_eval3.py').read().split('# ---------------- held-out test set')[0])
T = dict(num=NUM_A + NUM_B, bin=BIN_B + [c for c in BIN_C if c not in ('Joint_pain', 'Neck_pain', 'Low_back_pain')],
         cat=CAT_A + CAT_B)
F = feats(T)
tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(df, y))

def mean_abs_shap_tree(p, X):
    pre, clf = p.named_steps['pre'], p.named_steps['clf']
    sv = shap.TreeExplainer(clf).shap_values(pre.transform(X))
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv          # (n, f, k)
    return np.abs(sv).mean(axis=(0, 2))                             # LE encoding: one column per feature
def mean_abs_shap_linear(p, X, Xbg):
    pre, clf = p.named_steps['pre'], p.named_steps['clf']
    Z, Zb = pre.transform(X), pre.transform(Xbg)
    names = pre.get_feature_names_out(); mu = Zb.mean(0)
    contrib = np.abs(((Z - mu)[:, :, None] * clf.coef_.T[None, :, :])).mean(axis=(0, 2))   # exact linear SHAP
    out = {}
    for n, v in zip(names, contrib):    # sum one-hot columns back to their feature
        base = n.split('__', 1)[1]
        f = next(c for c in F if base == c or base.startswith(c + '_'))
        out[f] = out.get(f, 0) + v
    return np.array([out[f] for f in F])

R = {}
dev_xgb = pipe('XGBoost', T).fit(df.iloc[tr][F], y[tr])
a = mean_abs_shap_tree(dev_xgb, df.iloc[te][F]); b = mean_abs_shap_tree(dev_xgb, ext[F])
ext_xgb = pipe('XGBoost', T).fit(ext[F], y_ext); c = mean_abs_shap_tree(ext_xgb, ext[F])
dev_lr = pipe('Logistic Regression', T).fit(df.iloc[tr][F], y[tr])
d = mean_abs_shap_linear(dev_lr, df.iloc[te][F], df.iloc[tr][F])
ext_lr = pipe('Logistic Regression', T).fit(ext[F], y_ext); e = mean_abs_shap_linear(ext_lr, ext[F], ext[F])
rank = lambda v: list(np.array(F)[np.argsort(-v)])
R['features'] = F
for k, v in {'dev_xgb_on_dev': a, 'dev_xgb_on_ext': b, 'ext_xgb_on_ext': c, 'dev_lr': d, 'ext_lr': e}.items():
    R[k] = {'rank': rank(v), 'values': dict(zip(F, map(float, v)))}
def comp(u, v):
    return {'spearman': float(spearmanr(u, v).correlation),
            'top5_overlap': len(set(rank(u)[:5]) & set(rank(v)[:5])), 'top10_overlap': len(set(rank(u)[:10]) & set(rank(v)[:10]))}
R['compare'] = {'dev_vs_dev_model_on_ext': comp(a, b), 'dev_vs_ext_retrained_xgb': comp(a, c),
                'dev_lr_vs_ext_lr': comp(d, e), 'ext_xgb_vs_ext_lr': comp(c, e)}
json.dump(R, open(S + 'nh_shap_ext.json', 'w'), indent=1)
print(json.dumps(R['compare'], indent=1))
for k in ['dev_xgb_on_dev', 'ext_xgb_on_ext', 'dev_lr', 'ext_lr']: print(k, R[k]['rank'][:8])
