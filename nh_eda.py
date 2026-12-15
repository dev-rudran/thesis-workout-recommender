import json, numpy as np, pandas as pd, matplotlib, warnings
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
warnings.filterwarnings('ignore')
S = './'
F = S + 'figs/'; import os; os.makedirs(F, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e6e5e0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
df = pd.read_csv(S + 'nhanes_workout.csv'); out = {}

# Fig: class distribution
vc = df.Workout.value_counts()
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.barh(vc.index[::-1], vc.values[::-1], color=BLUE, height=0.62)
for i, v in enumerate(vc.values[::-1]):
    ax.text(v + 30, i, f'{v:,} ({v / len(df):.1%})', va='center', fontsize=8.5, color=INK)
ax.set_xlabel('Number of participants'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_xlim(0, vc.max() * 1.22)
plt.tight_layout(); plt.savefig(F + 'fig_nh_class_distribution.png', dpi=200); plt.close()
out['class_counts'] = vc.to_dict(); out['imbalance_ratio'] = float(vc.min() / vc.max())

# Fig: category share by age band and gender (sequential single hue)
df['Age band'] = pd.cut(df.Age, [19, 39, 59, 200], labels=['20-39', '40-59', '60+'])
tab = pd.crosstab([df.Gender, df['Age band']], df.Workout, normalize='index')[vc.index]
fig, ax = plt.subplots(figsize=(10, 3.8))
im = ax.imshow(tab.values, cmap='Blues', aspect='auto', vmin=0, vmax=0.7)
ax.set_xticks(range(len(tab.columns))); ax.set_xticklabels(tab.columns, rotation=35, ha='right', fontsize=8.5)
ax.set_yticks(range(len(tab.index))); ax.set_yticklabels([f'{g}, {a}' for g, a in tab.index], fontsize=8.5)
for i in range(tab.shape[0]):
    for j in range(tab.shape[1]):
        v = tab.values[i, j]; ax.text(j, i, f'{v:.0%}', ha='center', va='center', fontsize=7.5,
                                      color='white' if v > 0.4 else INK)
cb = plt.colorbar(im, ax=ax, fraction=0.025); cb.set_label('Share of group', fontsize=8.5)
ax.spines[:].set_visible(False)
plt.tight_layout(); plt.savefig(F + 'fig_nh_age_gender_heatmap.png', dpi=200); plt.close()
out['share_by_group'] = {f'{g}|{a}': {k: float(v) for k, v in r.items()} for (g, a), r in tab.iterrows()}

# Feature-target association: Cramer's V (categorical/binary) and eta-squared (numeric, Kruskal)
def cramers_v(x, y):
    ct = pd.crosstab(x, y); chi2, p, _, _ = stats.chi2_contingency(ct)
    n = ct.values.sum(); r, k = ct.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1)))), float(p)
assoc = {}
for c in ['Gender', 'Weight_goal', 'Activity_vs_peers', 'Daily_activity', 'Tried_lose_weight', 'Arthritis',
          'Heart_condition', 'Stroke', 'Asthma', 'Lung_disease', 'Diabetes', 'Hypertension', 'Joint_pain', 'Neck_pain',
          'Low_back_pain', 'Any_limitation', 'Walking_difficulty', 'Stooping_difficulty', 'Lifting_difficulty']:
    m = df[[c, 'Workout']].dropna(); v, p = cramers_v(m[c], m.Workout); assoc[c] = {'type': 'cramers_v', 'value': v, 'p': p}
for c in ['Age', 'Height_cm', 'Weight_kg', 'BMI']:
    m = df[[c, 'Workout']].dropna(); H, p = stats.kruskal(*[g[c].values for _, g in m.groupby('Workout')])
    k = m.Workout.nunique(); eps2 = (H - k + 1) / (len(m) - k)   # epsilon-squared effect size
    assoc[c] = {'type': 'epsilon_squared', 'value': float(eps2), 'p': float(p), 'H': float(H)}
out['association'] = dict(sorted(assoc.items(), key=lambda kv: -kv[1]['value']))
out['age_by_class'] = df.groupby('Workout').Age.median().to_dict()
out['female_share_by_class'] = df.groupby('Workout').Gender.apply(lambda s: float((s == 'Female').mean())).to_dict()
out['n_categories_dist'] = df.n_categories.value_counts().sort_index().to_dict()
out['summary'] = {c: {'mean': float(df[c].mean()), 'sd': float(df[c].std()), 'min': float(df[c].min()),
                      'max': float(df[c].max()), 'missing': int(df[c].isna().sum())}
                  for c in ['Age', 'Height_cm', 'Weight_kg', 'BMI']}
out['prevalence'] = {c: float(df[c].mean()) for c in ['Arthritis', 'Heart_condition', 'Stroke', 'Asthma', 'Lung_disease',
                     'Diabetes', 'Hypertension', 'Joint_pain', 'Neck_pain', 'Low_back_pain', 'Any_limitation',
                     'Walking_difficulty', 'Stooping_difficulty', 'Lifting_difficulty', 'Tried_lose_weight']}
out['cat_dist'] = {c: df[c].value_counts(normalize=True).to_dict() for c in ['Gender', 'Weight_goal', 'Activity_vs_peers', 'Daily_activity', 'Cycle']}
json.dump(out, open(S + 'nh_eda.json', 'w'), indent=1, default=float)
print(json.dumps({k: out[k] for k in ['imbalance_ratio', 'association', 'age_by_class', 'female_share_by_class', 'n_categories_dist', 'summary', 'prevalence', 'cat_dist']}, indent=1, default=float))
