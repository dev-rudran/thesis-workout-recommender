import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = './'; F = S + 'figs/'
R = json.load(open(S + 'nh_results.json'))
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e6e5e0'
C = {'kNN': '#2a78d6', 'Random Forest': '#eb6834', 'XGBoost': '#1baf7a', 'MLP': '#6250d6', 'Logistic Regression': '#e87ba4',
     'popularity_age_gender': '#52514e', 'most_frequent': '#a3a29b'}
LAB = {'popularity_age_gender': 'Popularity (age x gender)', 'most_frequent': 'Majority class'}
MK = {'kNN': 'o', 'Random Forest': 's', 'XGBoost': '^', 'MLP': 'D', 'Logistic Regression': 'v', 'popularity_age_gender': 'x', 'most_frequent': '+'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
models = ['kNN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression']

# repeated CV comparison: weighted F1 and hit@3, mean +- sd
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
order = models + ['popularity_age_gender', 'most_frequent']
for ax, m, t in [(axes[0], 'f1w', 'Weighted F1'), (axes[1], 'hit3', 'Hit rate at 3')]:
    for i, n in enumerate(order):
        mu, sd = R['rcv'][n][m]
        ax.errorbar(mu, i, xerr=sd, fmt=MK[n], color=C[n], ms=7, capsize=3, lw=1.5)
        ax.text(mu, i + 0.32, f'{mu:.3f}', ha='center', fontsize=8, color=INK)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LAB.get(n, n) for n in order]); ax.invert_yaxis()
    ax.set_xlabel(f'{t} (mean and SD over 15 folds)'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
axes[1].set_yticklabels([])
plt.tight_layout(); plt.savefig(F + 'fig_nh_rcv.png', dpi=200); plt.close()

# tiers
tiers = ['T1 basic', 'T2 +goals/activity', 'T3 full profile']; tl = ['T1 basic', 'T2 + goals and activity', 'T3 full profile']
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
w = 0.15; x = np.arange(3)
for ax, m, t in [(axes[0], 'f1w', 'Weighted F1'), (axes[1], 'hit3', 'Hit rate at 3')]:
    for j, n in enumerate(models):
        v = [R['test'][f'{tr}|{n}'][m] for tr in tiers]
        ax.bar(x + (j - 2) * w, v, w * 0.92, color=C[n], label=n)
    b = R['baselines']['popularity_age_gender'][m]
    ax.axhline(b, color=MUTED, ls='--', lw=1.2, label='Popularity baseline')
    ax.set_xticks(x); ax.set_xticklabels(tl); ax.set_ylabel(t); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    lo = min(min(R['test'][f'{tr}|{n}'][m] for tr in tiers for n in models), b)
    ax.set_ylim(lo - 0.04, None)
axes[0].legend(frameon=False, fontsize=8, ncol=2, loc='upper left')
plt.tight_layout(); plt.savefig(F + 'fig_nh_tiers.png', dpi=200); plt.close()

# learning curve
fr = sorted(R['learning_curve'], key=float)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, m, t in [(axes[0], 'f1w', 'Weighted F1'), (axes[1], 'hit3', 'Hit rate at 3')]:
    for n in models + ['popularity_age_gender']:
        xs = [R['learning_curve'][f]['n_train'] for f in fr]; ys = [R['learning_curve'][f][n][m] for f in fr]
        ax.plot(xs, ys, marker=MK[n], color=C[n], lw=2 if n in models else 1.4, ls='-' if n in models else '--', label=LAB.get(n, n), ms=6)
    ax.set_xlabel('Training records'); ax.set_ylabel(t); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
axes[1].legend(frameon=False, fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig(F + 'fig_nh_learning_curve.png', dpi=200); plt.close()

# confusion matrix (row-normalised) for best model
cm = np.array(R['confusion'], float); cmn = cm / cm.sum(1, keepdims=True); CL = R['classes']
fig, ax = plt.subplots(figsize=(8.6, 7)); im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
for i in range(len(CL)):
    for j in range(len(CL)):
        if cm[i, j] > 0: ax.text(j, i, f'{cmn[i, j]:.2f}', ha='center', va='center', fontsize=7, color='white' if cmn[i, j] > 0.55 else INK)
ax.set_xticks(range(len(CL))); ax.set_xticklabels(CL, rotation=40, ha='right', fontsize=8.5)
ax.set_yticks(range(len(CL))); ax.set_yticklabels(CL, fontsize=8.5); ax.set_xlabel('Predicted workout'); ax.set_ylabel('Actual primary workout')
ax.spines[:].set_visible(False); cb = plt.colorbar(im, ax=ax, fraction=0.04); cb.set_label('Share of actual class', fontsize=8.5)
plt.tight_layout(); plt.savefig(F + 'fig_nh_confusion.png', dpi=200); plt.close()
print('figs ok')
