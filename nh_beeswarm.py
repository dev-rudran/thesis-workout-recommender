"""Beeswarm plots and explanation stability for NHANES (XGBoost, full profile) and a SmartFit beeswarm.
Stability: (a) XGBoost retrained on 5 bootstrap resamples of the training set, (b) Random Forest (TreeExplainer)
and logistic regression (exact linear SHAP) compared with XGBoost, (c) permutation importance (from nh_shap.json).
Saves nh_beeswarm.json and figures."""
import json, pickle, numpy as np, pandas as pd, matplotlib, warnings, shap
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.pipeline import Pipeline
warnings.filterwarnings('ignore')
S = './'; F = S + 'figs/'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
src = open(S + 'nh_experiment.py').read(); g = {}
exec(compile(src[:src.index("RES = {'classes'")], 'helpers', 'exec'), g)
B = pickle.load(open(S + 'nh_results.pkl', 'rb')); RES = B['RES']; CL = B['CLASSES']; K = len(CL)
df, y = g['df'], g['y']; tr, te = B['tr'], B['te']
T = g['TIERS']['T3 full profile']; FE = g['feats'](T); NAMES = [f.replace('_', ' ') for f in FE]
pipe = B['FITTED']['T3 full profile|XGBoost']; pre = pipe.named_steps['pre']; clf = pipe.named_steps['clf']
Xte_raw = df.iloc[te][FE].reset_index(drop=True); Xte = pre.transform(Xte_raw)
sv = np.asarray(shap.TreeExplainer(clf).shap_values(Xte))
if sv.ndim == 3 and sv.shape[0] == K: sv = np.transpose(sv, (1, 2, 0))
base = shap.TreeExplainer(clf).expected_value
# display data: raw numeric/binary values (median/mode imputed), categorical as codes
disp = Xte_raw.copy()
for c in T['num']: disp[c] = disp[c].fillna(df.iloc[tr][c].median())
for c in T['bin']: disp[c] = disp[c].fillna(df.iloc[tr][c].mode()[0])
cats = pre.named_transformers_['cat'].named_steps['enc'].categories_
for j, c in enumerate(T['cat']):
    disp[c] = Xte[:, len(T['num']) + j]
disp = disp.astype(float)
out = {'cat_codes': {c: list(map(str, cats[j])) for j, c in enumerate(T['cat'])}}

def beeswarm(k, path, title=None, max_display=12):
    e = shap.Explanation(values=sv[:, :, k], base_values=np.full(len(sv), base[k]), data=disp.values, feature_names=NAMES)
    plt.figure()
    shap.plots.beeswarm(e, max_display=max_display, show=False, plot_size=(8, 5.2))
    ax = plt.gca(); ax.set_xlabel(f'SHAP value (impact on log-odds of "{CL[k]}")', fontsize=10)
    if title: ax.set_title(title, fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches='tight'); plt.close('all')
    order = np.argsort(-np.abs(sv[:, :, k]).mean(0))[:max_display]
    return [NAMES[i] for i in order]
out['beeswarm_order'] = {}
for cname, fn in [('Walking & hiking', 'walking'), ('Team sports', 'team'), ('Aerobics & dance', 'aerobics'),
                  ('Running & jogging', 'running'), ('Stretching & yoga', 'yoga'), ('Strength training', 'strength')]:
    k = CL.index(cname); out['beeswarm_order'][cname] = beeswarm(k, F + f'fig_nh_beeswarm_{fn}.png')
# numeric summaries that support the textual reading of each beeswarm
def eff(k, feat, lo_mask, hi_mask):
    i = FE.index(feat); s = sv[:, i, k]; return [float(s[lo_mask].mean()), float(s[hi_mask].mean())]
male = disp['Gender'].values == list(cats[T['cat'].index('Gender')]).index('Male')
young = disp['Age'].values < 40; old = disp['Age'].values >= 60
summ = {}
for cname in ['Walking & hiking', 'Team sports', 'Aerobics & dance', 'Running & jogging', 'Stretching & yoga', 'Strength training']:
    k = CL.index(cname)
    summ[cname] = {'gender_female_vs_male': eff(k, 'Gender', ~male, male), 'age_under40_vs_60plus': eff(k, 'Age', young, old)}
    for b in ['Tried_lose_weight', 'Joint_pain', 'Low_back_pain', 'Arthritis', 'Walking_difficulty', 'Hypertension']:
        v = disp[b].values == 1; summ[cname][b + '_no_vs_yes'] = eff(k, b, ~v, v)
    a = disp['Activity_vs_peers'].values; codes = list(cats[T['cat'].index('Activity_vs_peers')])
    summ[cname]['activity_vs_peers_less_more'] = eff(k, 'Activity_vs_peers', a == codes.index('Less'), a == codes.index('More'))
    wg = disp['Weight_goal'].values; wc = list(cats[T['cat'].index('Weight_goal')])
    summ[cname]['weight_goal_lose_vs_gain'] = eff(k, 'Weight_goal', wg == wc.index('Lose'), wg == wc.index('Gain'))
    bmi = disp['BMI'].values; summ[cname]['bmi_under25_vs_30plus'] = eff(k, 'BMI', bmi < 25, bmi >= 30)
    da = disp['Daily_activity'].values; summ[cname]['daily_activity_1_vs_3plus'] = eff(k, 'Daily_activity', da == 1, da >= 3)
out['mean_shap_by_group'] = summ

# ---------- stability (a): bootstrap retrains of XGBoost ----------
prm = {'clf__' + k: (tuple(v) if isinstance(v, list) else v) for k, v in RES['tuning']['T3 full profile|XGBoost']['params'].items()}
glob0 = np.abs(sv).mean((0, 2)); ranks = [glob0]
rng = np.random.default_rng(11)
for bsi in range(5):
    idx = rng.choice(tr, size=len(tr), replace=True)
    p = g['make_pipe']('XGBoost', T, prm, seed=bsi).fit(df.iloc[idx][FE], y[idx])
    s = np.asarray(shap.TreeExplainer(p.named_steps['clf']).shap_values(p.named_steps['pre'].transform(Xte_raw)))
    if s.ndim == 3 and s.shape[0] == K: s = np.transpose(s, (1, 2, 0))
    ranks.append(np.abs(s).mean((0, 2)))
R = np.array(ranks)
pair = [stats.spearmanr(R[i], R[j]).correlation for i in range(len(R)) for j in range(i + 1, len(R))]
top5 = [set(np.argsort(-r)[:5]) for r in R]
out['bootstrap'] = {'mean_pairwise_spearman': float(np.mean(pair)), 'min_pairwise_spearman': float(np.min(pair)),
                    'top5_sets': [[NAMES[i] for i in sorted(t, key=lambda i: -R[0][i])] for t in top5],
                    'top5_identical_in_all': bool(all(t == top5[0] for t in top5)),
                    'rank_of_feature_range': {NAMES[i]: [int(min(np.argsort(np.argsort(-r))[i] for r in R) + 1),
                                                         int(max(np.argsort(np.argsort(-r))[i] for r in R) + 1)] for i in np.argsort(-glob0)}}
print('bootstrap', out['bootstrap']['mean_pairwise_spearman'], out['bootstrap']['min_pairwise_spearman'], out['bootstrap']['top5_identical_in_all'], flush=True)

# ---------- stability (b): other models ----------
rf = B['FITTED']['T3 full profile|Random Forest']; sub = np.random.default_rng(3).choice(len(Xte_raw), 300, replace=False)
srf = np.asarray(shap.TreeExplainer(rf.named_steps['clf']).shap_values(rf.named_steps['pre'].transform(Xte_raw.iloc[sub]), check_additivity=False))
if srf.ndim == 3 and srf.shape[0] == K: srf = np.transpose(srf, (1, 2, 0))
g_rf = np.abs(srf).mean((0, 2))
lr = B['FITTED']['T3 full profile|Logistic Regression']; lpre = lr.named_steps['pre']; lclf = lr.named_steps['clf']
Xl_tr = lpre.transform(df.iloc[tr][FE]); Xl_te = lpre.transform(Xte_raw)
phi = (Xl_te - Xl_tr.mean(0))[:, :, None] * lclf.coef_.T[None, :, :]          # exact linear SHAP (log-odds), (n, p, K)
names_out = lpre.get_feature_names_out()
grp = []
for nm in names_out:
    part, col = nm.split('__', 1)
    base_f = col if col in FE else next(f for f in T['cat'] if col.startswith(f + '_'))
    grp.append(FE.index(base_f))
grp = np.array(grp); phi_f = np.stack([phi[:, grp == j, :].sum(1) for j in range(len(FE))], 1)
g_lr = np.abs(phi_f).mean((0, 2))
perm = json.load(open(S + 'nh_shap.json'))['permutation']; g_pi = np.array([perm[n][0] for n in NAMES])
def rk(v): return {NAMES[i]: int(r) for i, r in zip(range(len(v)), np.argsort(np.argsort(-v)) + 1)}
out['model_comparison'] = {'rank_xgb': rk(glob0), 'rank_rf': rk(g_rf), 'rank_lr': rk(g_lr), 'rank_perm': rk(g_pi),
                           'value_xgb': dict(zip(NAMES, map(float, glob0))), 'value_rf': dict(zip(NAMES, map(float, g_rf))),
                           'value_lr': dict(zip(NAMES, map(float, g_lr))),
                           'spearman': {'xgb_rf': float(stats.spearmanr(glob0, g_rf).correlation),
                                        'xgb_lr': float(stats.spearmanr(glob0, g_lr).correlation),
                                        'rf_lr': float(stats.spearmanr(g_rf, g_lr).correlation),
                                        'xgb_perm': float(stats.spearmanr(glob0, g_pi).correlation)},
                           'top5': {m: [NAMES[i] for i in np.argsort(-v)[:5]] for m, v in [('xgb', glob0), ('rf', g_rf), ('lr', g_lr), ('perm', g_pi)]}}
print(json.dumps(out['model_comparison']['spearman']), out['model_comparison']['top5'], flush=True)

# ---------- SmartFit beeswarm ----------
sd = pickle.load(open(S + 'shap_data.pkl', 'rb')); svs = np.asarray(sd['shap_values'])
if svs.ndim == 3 and svs.shape[0] == 24: svs = np.transpose(svs, (1, 2, 0))
pp = pickle.load(open(S + 'preprocessed.pkl', 'rb')); Xs = pp['X_test_le']; le_t = pp['le_target']
fn = sd['feature_names']; big = int(np.bincount(pp['y_test']).argmax())
# show raw category codes for categoricals and unscaled numerics where possible
e = shap.Explanation(values=svs[:, :, big], base_values=np.zeros(len(svs)), data=np.asarray(Xs, float), feature_names=[f.replace('_', ' ') for f in fn])
plt.figure(); shap.plots.beeswarm(e, max_display=8, show=False, plot_size=(8, 4.2))
plt.gca().set_xlabel(f'SHAP value (impact on log-odds of "{le_t.classes_[big]}")'); plt.tight_layout()
plt.savefig(F + 'fig_sf_beeswarm.png', dpi=200, bbox_inches='tight'); plt.close('all')
inj = fn.index('Injury'); out['smartfit_beeswarm_class'] = str(le_t.classes_[big])
codes = np.asarray(Xs)[:, inj]
out['smartfit_injury_shap_by_code'] = {str(c): [float(svs[codes == c, inj, big].mean()), int((codes == c).sum())] for c in np.unique(codes)}
json.dump(out, open(S + 'nh_beeswarm.json', 'w'), indent=1)
print('done')
