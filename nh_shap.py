"""SHAP on the best tree model (full profile tier) for NHANES. Also permutation importance cross-check."""
import pickle, json, numpy as np, pandas as pd, matplotlib, warnings, shap
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')
S = './'; F = S + 'figs/'
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e6e5e0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
B = pickle.load(open(S + 'nh_results.pkl', 'rb')); RES = B['RES']; CL = B['CLASSES']; K = len(CL)
df = pd.read_csv(S + 'nhanes_workout.csv'); te = B['te']; tr = B['tr']
t = B['TIERS']['T3 full profile']; FEATS = t['num'] + t['cat'] + t['bin']
tree = max(['Random Forest', 'XGBoost'], key=lambda n: RES['test'][f'T3 full profile|{n}']['f1w'])
pipe = B['FITTED'][f'T3 full profile|{tree}']
Xte_raw = df.iloc[te][FEATS]; Xte = pipe.named_steps['pre'].transform(Xte_raw)
NAMES = [f.replace('_', ' ') for f in FEATS]
expl = shap.TreeExplainer(pipe.named_steps['clf'])
sv = expl.shap_values(Xte)
sv = np.stack(sv, 2) if isinstance(sv, list) else np.asarray(sv)      # (n, f, K)
print('shap shape', sv.shape, 'model', tree)
glob = np.abs(sv).mean((0, 2)); order = np.argsort(-glob)
per_class = np.abs(sv).mean(0)                                         # (f, K)
out = {'model': tree, 'global': {NAMES[i]: float(glob[i]) for i in order},
       'per_class': {CL[k]: {NAMES[i]: float(per_class[i, k]) for i in np.argsort(-per_class[:, k])[:6]} for k in range(K)}}

# global bar
fig, ax = plt.subplots(figsize=(7.5, 6.2)); idx = order[::-1]
ax.barh([NAMES[i] for i in idx], glob[idx], color=BLUE, height=0.62)
for j, i in enumerate(idx): ax.text(glob[i] * 1.01 + 0.001, j, f'{glob[i]:.3f}', va='center', fontsize=8, color=INK)
ax.set_xlabel('Mean |SHAP value| (averaged over test records and classes)'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig(F + 'fig_nh_shap_global.png', dpi=200); plt.close()

# per-class heatmap (top 10 features)
top = order[:10]; M = per_class[top]
fig, ax = plt.subplots(figsize=(10, 4.6)); im = ax.imshow(M, cmap='Blues', aspect='auto')
ax.set_yticks(range(len(top))); ax.set_yticklabels([NAMES[i] for i in top], fontsize=8.5)
ax.set_xticks(range(K)); ax.set_xticklabels(CL, rotation=35, ha='right', fontsize=8.5)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7, color='white' if M[i, j] > M.max() * 0.6 else INK)
cb = plt.colorbar(im, ax=ax, fraction=0.025); cb.set_label('Mean |SHAP|', fontsize=8.5); ax.spines[:].set_visible(False)
plt.tight_layout(); plt.savefig(F + 'fig_nh_shap_per_class.png', dpi=200); plt.close()

# direction: correlation between feature value and SHAP for each class (sign of effect)
Xv = Xte_raw.copy()
for c in t['cat']: Xv[c] = pipe.named_steps['pre'].named_transformers_['cat'].transform(Xte_raw[t['cat']])[:, t['cat'].index(c)]
Xv = Xv.apply(pd.to_numeric, errors='coerce')
direction = {}
for k in range(K):
    d = {}
    for i, f in enumerate(FEATS):
        x = Xv[f].values; s = sv[:, i, k]; ok = ~np.isnan(x)
        if np.nanstd(x) > 0 and ok.sum() > 30:
            d[NAMES[i]] = float(stats.spearmanr(x[ok], s[ok]).correlation)
    direction[CL[k]] = dict(sorted(d.items(), key=lambda kv: -abs(kv[1]))[:6])
out['direction_spearman'] = direction
enc_cats = pipe.named_steps['pre'].named_transformers_['cat'].named_steps['enc'].categories_
out['cat_encoding'] = {c: list(map(str, enc_cats[j])) for j, c in enumerate(t['cat'])}

# Age dependence for 4 classes
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
ai = FEATS.index('Age')
for ax, cname in zip(axes, ['Walking & hiking', 'Running & jogging', 'Team sports', 'Stretching & yoga']):
    k = CL.index(cname); ax.scatter(Xte_raw.Age, sv[:, ai, k], s=6, alpha=0.35, color=BLUE, linewidths=0)
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_title(cname, fontsize=9.5, color=INK); ax.set_xlabel('Age (years)')
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
axes[0].set_ylabel('SHAP value of Age')
plt.tight_layout(); plt.savefig(F + 'fig_nh_shap_age.png', dpi=200); plt.close()

# local explanations: 3 profiles
P = pipe.predict_proba(Xte_raw); pred = P.argmax(1); raw = Xte_raw.reset_index(drop=True)
picks = {}
def first(mask):
    w = np.where(mask)[0]; return int(w[0]) if len(w) else None
ytrue = df.iloc[te].Workout.map({c: i for i, c in enumerate(CL)}).values
picks['man aged 20-39'] = first((raw.Age < 40) & (raw.Gender == 'Male') & (pred == CL.index('Team sports')) & (ytrue == pred))
picks['woman aged 20-59'] = first((raw.Age < 60) & (raw.Gender == 'Female') & (pred == CL.index('Aerobics & dance')) & (ytrue == pred))
picks['adult aged 60+ with arthritis'] = first((raw.Age >= 60) & (raw.Arthritis == 1) & (pred == CL.index('Walking & hiking')) & (ytrue == pred))
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2)); out['local'] = {}
for ax, (lab, i) in zip(axes, picks.items()):
    if i is None: ax.axis('off'); continue
    k = pred[i]; s = sv[i, :, k]; o = np.argsort(-np.abs(s))[:8][::-1]
    ax.barh([f'{NAMES[j]} = {raw.iloc[i][FEATS[j]]}' for j in o], s[o], color=[ORANGE if v > 0 else BLUE for v in s[o]], height=0.6)
    ax.axvline(0, color=MUTED, lw=0.8); ax.set_title(f'{lab}\npredicted: {CL[k]} (p = {P[i, k]:.2f})', fontsize=9, color=INK)
    ax.tick_params(axis='y', labelsize=7.5); ax.set_xlabel('SHAP value (towards / away from predicted class)', fontsize=8)
    top3 = np.argsort(-P[i])[:3]
    out['local'][lab] = {'profile': {f: (None if pd.isna(raw.iloc[i][f]) else (raw.iloc[i][f].item() if hasattr(raw.iloc[i][f], 'item') else raw.iloc[i][f])) for f in FEATS},
                         'predicted': CL[k], 'p': float(P[i, k]), 'top3': [[CL[c], float(P[i, c])] for c in top3],
                         'true': df.iloc[te].iloc[i].Workout,
                         'contrib': {NAMES[j]: float(s[j]) for j in np.argsort(-np.abs(s))[:6]}}
plt.tight_layout(); plt.savefig(F + 'fig_nh_shap_local.png', dpi=200); plt.close()

# permutation importance cross-check (raw features, weighted F1)
pi = permutation_importance(pipe, Xte_raw, B['RES'] and pd.Series(df.iloc[te].Workout).map({c: i for i, c in enumerate(CL)}).values,
                            scoring='f1_weighted', n_repeats=10, random_state=42, n_jobs=-1)
out['permutation'] = {NAMES[i]: [float(pi.importances_mean[i]), float(pi.importances_std[i])] for i in np.argsort(-pi.importances_mean)}
rho = stats.spearmanr(glob, pi.importances_mean)
out['rank_agreement_spearman'] = [float(rho.correlation), float(rho.pvalue)]
json.dump(out, open(S + 'nh_shap.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:6000])
