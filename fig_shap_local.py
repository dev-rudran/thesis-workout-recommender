"""Figure 3.19: SHAP contributions for three correct recommendations (readable version of the plot in nh_shap.py)."""
import sys, numpy as np, pandas as pd, shap, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.argv = ['x']
exec(open('./nh_eval3.py').read().split('# ---------------- held-out test set')[0])
from sklearn.model_selection import StratifiedShuffleSplit
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e6e5e0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
t = TIERS['T3']; FEATS = feats(t)
tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(df, y))
p = pipe('XGBoost', t).fit(df.iloc[tr][FEATS], y[tr])
raw = df.iloc[te][FEATS].reset_index(drop=True); X = p.named_steps['pre'].transform(raw)
sv = np.asarray(shap.TreeExplainer(p.named_steps['clf']).shap_values(X))
if sv.shape[1] == K: sv = np.moveaxis(sv, 1, 2)
P = p.predict_proba(raw); pred = P.argmax(1); yt = y[te]
def first(m): w = np.where(m)[0]; return int(w[0])
picks = [('Man, 24', first((raw.Age < 40) & (raw.Gender == 'Male') & (pred == CLASSES.index('Team sports')) & (yt == pred))),
         ('Woman, 30', first((raw.Age < 60) & (raw.Gender == 'Female') & (pred == CLASSES.index('Aerobics & dance')) & (yt == pred))),
         ('Man, 77, with arthritis', first((raw.Age >= 60) & (raw.Arthritis == 1) & (pred == CLASSES.index('Walking & hiking')) & (yt == pred)))]
def show(f, v):
    if pd.isna(v): return 'not given'
    if f in BIN_B + BIN_C: return 'yes' if v == 1 else 'no'
    if f in ('Height_cm', 'Weight_kg'): return f'{v:.0f}'
    if f == 'BMI': return f'{v:.1f}'
    if f in ('Age', 'Daily_activity'): return f'{v:.0f}'
    return str(v).lower()
LAB = {'Height_cm': 'Height (cm)', 'Weight_kg': 'Weight (kg)', 'Daily_activity': 'Daily activity level',
       'Tried_lose_weight': 'Tried to lose weight', 'Weight_goal': 'Weight goal', 'Activity_vs_peers': 'Activity vs peers'}
fig, axes = plt.subplots(3, 1, figsize=(8.6, 11.5))
for ax, (lab, i) in zip(axes, picks):
    k = pred[i]; s = sv[i, :, k]; o = np.argsort(-np.abs(s))[:8][::-1]
    names = [f"{LAB.get(FEATS[j], FEATS[j].replace('_', ' '))} = {show(FEATS[j], raw.iloc[i][FEATS[j]])}" for j in o]
    ax.barh(names, s[o], color=[ORANGE if v > 0 else BLUE for v in s[o]], height=0.62)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_title(f'{lab} \u2192 {CLASSES[k].lower()} (probability {P[i, k]:.2f})', fontsize=13, color=INK)
    ax.tick_params(axis='y', labelsize=12); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    print(lab, int(raw.Age[i]), raw.Gender[i], CLASSES[k], round(P[i, k], 3))
axes[-1].set_xlabel('SHAP value (+ towards the recommended workout, \u2212 away from it)', fontsize=12)
fig.tight_layout(); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else './figs/fig_nh_shap_local.png', dpi=200); plt.close()
