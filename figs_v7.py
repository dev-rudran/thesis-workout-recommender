import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R = json.load(open('./nh_eval3.json')); O = './figs/'
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']; G = '#9a9a95'; INK = '#333333'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888',
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.axisbelow': True})
MODELS = ['kNN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression', 'Popularity']
SHORT = ['k-NN', 'Random\nForest', 'XGBoost', 'MLP', 'Logistic\nregression', 'Popularity\nbaseline']
GROUPS = [('Single label', [('acc', 'Accuracy'), ('f1w', 'Weighted F1'), ('f1m', 'Macro F1'), ('bacc', 'Balanced accuracy'),
                            ('mcc', 'MCC'), ('kappa', "Cohen's kappa")]),
          ('Ranked shortlist', [('hit3', 'Hit rate at 3'), ('mrr', 'MRR'), ('ndcg5', 'NDCG@5'), ('anyhit3', 'Any-hit at 3')]),
          ('Probabilities', [('logloss', 'Log-loss'), ('brier', 'Brier score'), ('ece', 'ECE'), ('auc', 'Macro AUC')]),
          ('Beyond accuracy', [('cov1', 'Coverage, top 1'), ('cov3', 'Coverage, top 3')])]
LOWER = {'logloss', 'brier', 'ece'}
rows = [(g, k, lab) for g, ms in GROUPS for k, lab in ms]
V = np.array([[R['rcv'][m][k][0] for m in MODELS] for _, k, _ in rows])
RK = np.array([np.argsort(np.argsort(v if k in LOWER else -v)) + 1 for v, (_, k, _) in zip(V, rows)])
RV = np.round(V, 3)
BEST = np.array([(r == (r.min() if k in LOWER else r.max())) for r, (_, k, _) in zip(RV, rows)])
fig, ax = plt.subplots(figsize=(7.6, 7.4))
ax.imshow(RK, cmap='Blues_r', vmin=0.5, vmax=8, aspect='auto')
for i in range(len(rows)):
    for j in range(len(MODELS)):
        k = rows[i][1]; v = V[i, j]
        s = f'{v:.2f}' if k in ('logloss',) else f'{v:.3f}'
        ax.text(j, i, s, ha='center', va='center', fontsize=8.5, color='white' if RK[i, j] <= 2 else INK,
                fontweight='bold' if BEST[i, j] else 'normal')
ax.set_xticks(range(len(MODELS)), SHORT, fontsize=9); ax.xaxis.tick_top()
ax.set_yticks(range(len(rows)), [r[2] for r in rows], fontsize=9)
y0 = 0
for g, ms in GROUPS:
    ax.axhline(y0 - 0.5, color='white', lw=3)
    ax.text(-2.9, y0 + len(ms) / 2 - 0.5, g, rotation=90, ha='center', va='center', fontsize=9, fontweight='bold', color=INK)
    y0 += len(ms)
ax.set_xlim(-0.5, len(MODELS) - 0.5)
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(O + 'fig_metric_ranks.png', dpi=200); plt.close()

# external validation: development (repeated CV) vs independent 2005-2006 cycle
ms = [('mcc', 'MCC'), ('f1w', 'Weighted F1'), ('hit3', 'Hit rate at 3'), ('mrr', 'MRR'), ('ndcg5', 'NDCG@5'), ('anyhit3', 'Any-hit at 3')]
ser = [('Popularity', 'Popularity', 'Popularity baseline', G), ('XGBoost', 'T3|XGBoost', 'XGBoost', C[1]),
       ('Logistic Regression', 'T3|Logistic Regression', 'Logistic regression', C[0])]
fig, axs = plt.subplots(1, len(ms), figsize=(10, 3.4))
for ax, (k, lab) in zip(axs, ms):
    for j, (dev, ext, name, col) in enumerate(ser):
        a, b = R['rcv'][dev][k][0], R['external'][ext][k]
        ax.plot([0, 1], [a, b], '-o', color=col, lw=2, ms=6, label=name)
    ax.set_xticks([0, 1], ['1999-2004\n(CV)', '2005-2006\n(external)'], fontsize=8); ax.set_xlim(-0.3, 1.3)
    ax.set_title(lab, fontsize=10); ax.grid(axis='y', color='#e6e6e6'); ax.locator_params(axis='y', nbins=5)
    ax.tick_params(axis='y', labelsize=8)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(O + 'fig_external.png', dpi=200); plt.close()

# coverage of workout categories
fig, ax = plt.subplots(figsize=(7.5, 3.3)); x = np.arange(len(MODELS))
c1 = [R['rcv'][m]['cov1'][0] * 11 for m in MODELS]; c3 = [R['rcv'][m]['cov3'][0] * 11 for m in MODELS]
ax.bar(x - 0.19, c1, 0.36, color=C[0], label='Recommended first to at least one user')
ax.bar(x + 0.19, c3, 0.36, color=C[2], label='Appears in at least one top-3 list')
for i in range(len(MODELS)):
    ax.text(x[i] - 0.19, c1[i] + 0.15, f'{c1[i]:.1f}', ha='center', fontsize=8); ax.text(x[i] + 0.19, c3[i] + 0.15, f'{c3[i]:.1f}', ha='center', fontsize=8)
ax.set_xticks(x, SHORT, fontsize=9); ax.set_ylabel('Workout categories (of 11)'); ax.set_ylim(0, 12.5)
ax.grid(axis='y', color='#e6e6e6')
ax.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=2)
fig.tight_layout(); fig.savefig(O + 'fig_coverage.png', dpi=200); plt.close()

# guidelines overview
steps = [('G1', 'Check what the label means', 'behaviour, prescription or rule;\nvalidity checks before trusting scores'),
         ('G2', 'Compare with a popularity\nbaseline', 'most common choice per\nage band and gender'),
         ('G3', 'Choose measures by output\nand data', 'MCC, macro F1, MRR, NDCG,\nlog-loss, calibration, coverage'),
         ('G4', 'Keep the onboarding form short', 'age, gender, height, weight, goal,\nactivity habits; health as safety rules'),
         ('G5', 'Choose the model by the\nform of the output', 'shortlist: logistic regression;\nsingle label: tree ensemble'),
         ('G6', 'Choose the explanation form\nby the audience', 'bar, beeswarm or plain-language\nlocal reason; stable features only'),
         ('G7', 'Present a shortlist with\nreasons and limits', 'top 3, reasons, safety notes,\n"what similar people do"')]
fig, ax = plt.subplots(figsize=(8.2, 7.6)); ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) * 1.1 + 0.2); ax.axis('off')
phase = {0: 'Data and evaluation', 3: 'Model and explanation', 6: 'Delivery'}
for i, (g, h, t) in enumerate(steps):
    y = (len(steps) - 1 - i) * 1.1 + 0.25
    col = C[0] if i < 4 else (C[2] if i < 6 else C[1])
    ax.add_patch(FancyBboxPatch((0.2, y), 9.6, 0.86, boxstyle='round,pad=0.02,rounding_size=0.12', fc='#f3f6f9', ec=col, lw=1.4))
    ax.add_patch(FancyBboxPatch((0.35, y + 0.18), 0.9, 0.5, boxstyle='round,pad=0.02,rounding_size=0.1', fc=col, ec=col))
    ax.text(0.8, y + 0.43, g, ha='center', va='center', color='white', fontweight='bold', fontsize=11)
    ax.text(1.5, y + 0.43, h, ha='left', va='center', fontsize=10, fontweight='bold', color=INK)
    ax.text(5.6, y + 0.43, t, ha='left', va='center', fontsize=9, color=INK)
    if i < len(steps) - 1: ax.annotate('', xy=(0.8, y - 0.22), xytext=(0.8, y + 0.02), arrowprops=dict(arrowstyle='->', color=G, lw=1.2))
fig.tight_layout(); fig.savefig(O + 'fig_guidelines.png', dpi=200); plt.close()
print('ok')

# ---------------- Chapter 4 figures recomputed with the tie and smoothing rules ----------------
INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#e6e5e0'
CC = {'kNN': '#2a78d6', 'Random Forest': '#eb6834', 'XGBoost': '#1baf7a', 'MLP': '#6250d6', 'Logistic Regression': '#e87ba4',
      'Popularity': '#52514e', 'Majority': '#a3a29b'}
LAB = {'Popularity': 'Popularity (age x gender)', 'Majority': 'Majority class', 'kNN': 'kNN'}
MK = {'kNN': 'o', 'Random Forest': 's', 'XGBoost': '^', 'MLP': 'D', 'Logistic Regression': 'v', 'Popularity': 'x', 'Majority': '+'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
models = ['kNN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression']
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6)); order = models + ['Popularity', 'Majority']
for ax, m, t in [(axes[0], 'f1w', 'Weighted F1'), (axes[1], 'hit3', 'Hit rate at 3')]:
    for i, n in enumerate(order):
        mu, sd = R['rcv'][n][m]
        ax.errorbar(mu, i, xerr=sd, fmt=MK[n], color=CC[n], ms=7, capsize=3, lw=1.5)
        ax.text(mu, i + 0.32, f'{mu:.3f}', ha='center', fontsize=10, color=INK2)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LAB.get(n, n) for n in order]); ax.invert_yaxis()
    ax.set_xlabel(t); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
axes[1].set_yticklabels([])
plt.tight_layout(); plt.savefig(O + 'fig_nh_rcv.png', dpi=200); plt.close()
tiers = ['T1', 'T2', 'T3']; tl = ['T1\nbasic', 'T2\n+ goals,\nactivity', 'T3\nfull profile']
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True); w = 0.15; x = np.arange(3)
for ax, m, t in [(axes[0], 'f1w', 'Weighted F1'), (axes[1], 'hit3', 'Hit rate at 3')]:
    for j, n in enumerate(models):
        ax.bar(x + (j - 2) * w, [R['test_tiers'][f'{tr}|{n}'][m] for tr in tiers], w * 0.92, color=CC[n], label=n)
    b = R['test']['Popularity'][m]; ax.axhline(b, color=MUTED, ls='--', lw=1.2, label='Popularity baseline')
    ax.set_xticks(x); ax.set_xticklabels(tl); ax.set_ylabel(t); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    lo = min(min(R['test_tiers'][f'{tr}|{n}'][m] for tr in tiers for n in models), b); ax.set_ylim(lo - 0.04, None)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
axes[0].legend(frameon=False, fontsize=10, ncol=2, loc='upper left')
plt.tight_layout(); plt.savefig(O + 'fig_nh_tiers.png', dpi=200); plt.close()
fr = sorted(R['learning_curve'], key=float)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, m, t in [(axes[0], 'f1w', 'Weighted F1'), (axes[1], 'hit3', 'Hit rate at 3')]:
    for n in models + ['Popularity']:
        xs = [R['learning_curve'][f]['n_train'] for f in fr]; ys = [R['learning_curve'][f][n][m] for f in fr]
        ax.plot(xs, ys, marker=MK[n], color=CC[n], lw=2 if n in models else 1.4, ls='-' if n in models else '--', label=LAB.get(n, n), ms=6)
    ax.set_xlabel('Training records'); ax.set_ylabel(t); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
axes[1].legend(frameon=False, fontsize=10, loc='lower right')
plt.tight_layout(); plt.savefig(O + 'fig_nh_learning_curve.png', dpi=200); plt.close()
plt.rcParams.update({'font.family': 'DejaVu Sans'})
NAMES5 = ['kNN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression']
S5 = ['k-NN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression']
d = [R['test'][n]['depart'] for n in NAMES5]
fig, ax = plt.subplots(figsize=(7.5, 3.4)); x5 = np.arange(5)
ax.bar(x5 - 0.19, [100 * v['model_correct'] for v in d], 0.36, color=C[0], label="Model's recommendation correct")
ax.bar(x5 + 0.19, [100 * v['pop_correct'] for v in d], 0.36, color=G, label='Popular choice correct')
ax.set_xticks(x5, ['%s\n(differs in %.0f%%)' % (a, 100 * v['share']) for a, v in zip(S5, d)], fontsize=8.5)
ax.set_ylabel('Share of disagreement cases (%)'); ax.set_ylim(0, 36); ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper center')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.grid(axis='y', color='#e6e6e6'); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(O + 'fig_nh_personalisation.png', dpi=200); plt.close()
print('ch4 figs ok')

import re as _re
md = open('./text/ch4_v3.md').read()
a = md.index('!TABLE 4.11 |'); b = md.index('\n\n', a)
rows = [[x.strip() for x in l.strip().strip('|').split('|')] for l in md[a:b].split('\n')[1:] if l.startswith('|') and not _re.match(r'\|\s*-', l)][1:]
names = [r[0].replace(' (Table 4.9)', ' (main model)') for r in rows]
f1 = [float(r[2]) for r in rows]; h3 = [float(r[3]) for r in rows]; ah = [float(r[5]) for r in rows]
plt.rcParams.update({'font.family': 'DejaVu Sans'})
fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.6), sharey=True); yy = np.arange(len(names))[::-1]
for ax, v, lab in zip(axs, [f1, h3, ah], ['Weighted F1', 'Hit rate at 3', 'Any-hit at 3']):
    ax.scatter(v, yy, s=46, color=[G if i == 0 else C[0] for i in range(len(v))], zorder=3); ax.axvline(v[0], color=G, ls='--', lw=1)
    ax.set_xlabel(lab); pad = (max(v) - min(v)) * 0.25; ax.set_xlim(min(v) - pad, max(v) + pad); ax.locator_params(axis='x', nbins=4)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
axs[0].set_yticks(yy, names, fontsize=8.5); fig.tight_layout(); fig.savefig(O + 'fig_nh_improve.png', dpi=200); plt.close()
print('improve fig ok')
