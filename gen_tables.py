"""Appendix 3 tables from nh_eval3.json (and a stratified dummy on the test set)."""
import json, sys, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.argv = ['x']
exec(open('./code/nh_eval3.py').read().split('# ---------------- held-out test set')[0])
from sklearn.dummy import DummyClassifier
R = json.load(open(S + 'nh_eval3.json'))
tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=42).split(df, y))
dm = DummyClassifier(strategy='stratified', random_state=42).fit(df.iloc[tr][['Age']], y[tr])
strat = metrics(y[te], dm.predict_proba(df.iloc[te][['Age']]), REL[te])
f3 = lambda v: f'{v:.3f}'; f4 = lambda v: f'{v:.4f}'
def fl(k, v): return f'{v:.2f}' if k == 'logloss' else f'{v:.3f}'
def fp(p): return '<0.001' if p < 0.001 else f'{p:.3f}'
MODELS = ['kNN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic Regression']
NM = {'kNN': 'k-NN', 'Logistic Regression': 'Logistic regression', 'Popularity': 'Popularity (age x gender)', 'Majority': 'Majority class'}
nm = lambda n: NM.get(n, n)
M = [('acc', 'Accuracy'), ('f1w', 'Weighted F1'), ('f1m', 'Macro F1'), ('bacc', 'Balanced accuracy'), ('mcc', 'MCC'), ('kappa', "Cohen's kappa"),
     ('hit3', 'Hit rate at 3'), ('hit5', 'Hit rate at 5'), ('mrr', 'MRR'), ('ndcg5', 'NDCG@5'), ('ndcg10', 'NDCG@10'), ('anyhit3', 'Any-hit at 3'),
     ('logloss', 'Log-loss'), ('brier', 'Brier score'), ('ece', 'ECE'), ('auc', 'Macro AUC'), ('cov1', 'Coverage, top 1'), ('cov3', 'Coverage, top 3')]
COLS = ['Majority', 'Popularity'] + MODELS
HDR = ['Majority', 'Popularity', 'k-NN', 'Random Forest', 'XGBoost', 'MLP', 'Logistic regression']
NOTE = '!NOTE Coverage is the share of the 11 workout categories. Log-loss, Brier score and ECE: lower is better. Baseline probabilities use add-one smoothing; ties between equal scores are broken at random with a fixed seed.'
def table(num, title, getter, cols=COLS, hdr=HDR, note=NOTE):
    out = [f'!TABLE {num} | {title}', '| Measure | ' + ' | '.join(hdr) + ' |', '|' + '---|' * (len(hdr) + 1)]
    for k, l in M: out.append(f'| {l} | ' + ' | '.join(getter(c, k) for c in cols) + ' |')
    if note: out.append(note)
    return '\n'.join(out)
A = ['@@APX3']
A.append(table('A3.16', 'Extended Evaluation Measures on NHANES, Repeated Cross-Validation (Mean and Standard Deviation Over 15 Folds)',
               lambda c, k: f"{fl(k, R['rcv'][c][k][0])} ({R['rcv'][c][k][1]:.3f})"))
A.append(table('A3.17', 'Difference From the Popularity Baseline on Repeated Cross-Validation (Corrected Resampled t-Test, p in Brackets)',
               lambda c, k: f"{R['ttest_vs_pop'][c][k]['diff']:+.3f} ({fp(R['ttest_vs_pop'][c][k]['p'])})", cols=MODELS, hdr=HDR[2:], note=None))
P = json.load(open(S + 'proto_eval.json'))
A.append(table('A3.18', 'Independent Validation on NHANES 2005-2006 (Models Trained on 1999-2004, n = 2,938)',
               lambda c, k: fl(k, P['proto_no_rules'][k]) if c == 'Prototype' else fl(k, R['external'][c if c in ('Majority', 'Popularity') else 'T3|' + c][k]),
               cols=COLS + ['Prototype'], hdr=HDR + ['Prototype (short form)'],
               note='!NOTE Full profile (tier T3) for the five models; the three pain items were not collected in 2005-2006 and are imputed. The prototype uses logistic regression on the short onboarding form (tier T2) without safety rules. Baseline probabilities use add-one smoothing; ties are broken at random with a fixed seed.'))
A.append(table('A3.19', 'Extended Evaluation Measures on the NHANES Test Set (n = 1,545)', lambda c, k: fl(k, R['test'][c][k])))
A.append(table('A3.20', 'Extended Evaluation Measures on the Temporal Split (Trained on 1999-2002, Tested on 2003-2004)', lambda c, k: fl(k, R['temporal'][c][k])))
mc = R['mcnemar']
rows = ['!TABLE A3.21 | McNemar Tests on the NHANES Test Set (Single Recommendation, n = 1,545)',
        '| Comparison | Only the first method correct | Only the second method correct | Chi-squared | p |', '|---|---|---|---|---|']
for k, v in mc.items():
    a, b = k.split(' vs ')
    rows.append(f"| {nm(a)} vs {nm(b)} | {v['first_only_correct']} | {v['second_only_correct']} | {v['chi2']:.2f} | {fp(v['p'])} |")
rows.append(f"!NOTE Chi-squared with continuity correction, 1 degree of freedom. Friedman test over the 15 cross-validation folds for weighted F1 of the five models: chi-squared = {R['friedman_f1w']['chi2']:.2f}, p < 0.001.")
A.append('\n'.join(rows))
bt = R['test']
rows = ['!TABLE A3.22 | Effect of Class Weights on the NHANES Test Set', '| Model | Accuracy | Macro F1 | Balanced accuracy | Hit rate at 3 |', '|---|---|---|---|---|']
for n in ['Random Forest', 'XGBoost']:
    rows.append(f"| {n} | {f4(bt[n]['acc'])} | {f4(bt[n]['f1m'])} | {f4(bt[n]['bacc'])} | {f4(bt[n]['hit3'])} |")
    b = R['balanced'][n]
    rows.append(f"| {n}, class-weighted | {f4(b['acc'])} | {f4(b['f1m'])} | {f4(b['bacc'])} | {f4(b['hit3'])} |")
A.append('\n'.join(rows))
lc = R['learning_curve']
rows = ['!TABLE A3.23 | Learning Curve on the NHANES Test Set (Weighted F1 / Hit Rate at 3)',
        '| Training records | ' + ' | '.join(nm(n) for n in MODELS + ['Popularity']) + ' |', '|' + '---|' * 7]
for f in sorted(lc, key=float):
    rows.append(f"| {lc[f]['n_train']:,} | " + ' | '.join(f"{lc[f][n]['f1w']:.4f} / {lc[f][n]['hit3']:.4f}" for n in MODELS + ['Popularity']) + ' |')
A.append('\n'.join(rows))
open('./text/apx3.md', 'w').write('\n\n'.join(A) + '\n')

# replacements for tables first published in Chapter 4
B = []
t = R['test']
def ci(n, k): c = t[n]['ci'][k]; return f'<br>[{c[0]:.3f}, {c[1]:.3f}]'
rows = ['@@A3.7', '!TABLE A3.7 | NHANES test-set results, full profile (n = 1,545; 95% bootstrap confidence intervals in brackets)',
        '| Model | Accuracy | Weighted F1 | Macro F1 | Balanced accuracy | Hit rate at 3 | NDCG@5 | NDCG@10 |', '|' + '---|' * 8,
        f"| Dummy, stratified | {f4(strat['acc'])} | {f4(strat['f1w'])} | {f4(strat['f1m'])} | {f4(strat['bacc'])} | {f4(strat['hit3'])} | {f4(strat['ndcg5'])} | {f4(strat['ndcg10'])} |"]
for n in ['Majority', 'Popularity'] + MODELS:
    lab = 'Dummy, majority class' if n == 'Majority' else nm(n)
    rows.append(f"| {lab} | {f4(t[n]['acc'])}{ci(n,'acc')} | {f4(t[n]['f1w'])}{ci(n,'f1w')} | {f4(t[n]['f1m'])} | {f4(t[n]['bacc'])} | {f4(t[n]['hit3'])}{ci(n,'hit3')} | {f4(t[n]['ndcg5'])}{ci(n,'ndcg5')} | {f4(t[n]['ndcg10'])} |")
rows.append('!NOTE Ties between equal scores are broken at random with a fixed seed; baseline probabilities use add-one smoothing.')
B.append('\n'.join(rows))
rc = R['rcv']
rows = ['@@A3.8', '!TABLE A3.8 | Repeated cross-validation on NHANES, full profile (mean and standard deviation over 15 folds)',
        '| Model | Accuracy | Weighted F1 | Macro F1 | Hit rate at 3 | NDCG@5 |', '|' + '---|' * 6]
for n in ['Majority', 'Popularity'] + MODELS:
    rows.append(f"| {nm(n)} | " + ' | '.join(f"{rc[n][k][0]:.4f} ({rc[n][k][1]:.4f})" for k in ['acc', 'f1w', 'f1m', 'hit3', 'ndcg5']) + ' |')
B.append('\n'.join(rows))
tt = R['ttest_vs_pop']
rows = ['@@A3.9', '!TABLE A3.9 | Difference from the popularity baseline on repeated cross-validation (corrected resampled t-test, 14 degrees of freedom)',
        '| Model | Accuracy | Weighted F1 | Macro F1 | Hit rate at 3 | NDCG@5 |', '|' + '---|' * 6]
for n in MODELS:
    rows.append(f"| {nm(n)} | " + ' | '.join(f"{tt[n][k]['diff']:+.4f} (p {'< 0.001' if tt[n][k]['p'] < 0.001 else '= ' + format(tt[n][k]['p'], '.3f')})" for k in ['acc', 'f1w', 'f1m', 'hit3', 'ndcg5']) + ' |')
B.append('\n'.join(rows))
tr_ = R['test_tiers']
rows = ['@@A3.11', '!TABLE A3.11 | NHANES test-set results by feature tier (weighted F1 / hit rate at 3)',
        '| Model | T1 Basic | T2 + goals and activity | T3 Full profile |', '|---|---|---|---|']
for n in MODELS:
    rows.append(f"| {nm(n)} | " + ' | '.join(f"{tr_[f'{x}|{n}']['f1w']:.4f} / {tr_[f'{x}|{n}']['hit3']:.4f}" for x in ['T1', 'T2', 'T3']) + ' |')
rows.append(f"!NOTE Popularity baseline on the same test set: {t['Popularity']['f1w']:.4f} / {t['Popularity']['hit3']:.4f}.")
B.append('\n'.join(rows))
tp = R['temporal']
rows = ['@@A3.13', '!TABLE A3.13 | Temporal validation: trained on 1999-2002, tested on 2003-2004',
        '| Model | Accuracy | Weighted F1 | Macro F1 | Hit rate at 3 | NDCG@5 |', '|' + '---|' * 6]
for n in ['Majority', 'Popularity'] + MODELS:
    rows.append(f"| {nm(n)} | " + ' | '.join(f4(tp[n][k]) for k in ['acc', 'f1w', 'f1m', 'hit3', 'ndcg5']) + ' |')
B.append('\n'.join(rows))
rows = ['@@A3.14', "!TABLE A3.14 | Test-set cases where the model's first recommendation differs from the popularity baseline",
        "| Model | Agreement with popularity | Cases of disagreement | Model correct | Popular choice correct | Model's choice done by the person | Popular choice done by the person |", '|' + '---|' * 7]
for n in MODELS:
    d = t[n]['depart']
    rows.append(f"| {nm(n)} | {100 * (1 - d['share']):.1f}% | {d['n']} | {100 * d['model_correct']:.1f}% | {100 * d['pop_correct']:.1f}% | {100 * d['model_done']:.1f}% | {100 * d['pop_done']:.1f}% |")
B.append('\n'.join(rows))
open('./text/apx_replace.md', 'w').write('\n\n'.join(B) + '\n')
print(strat['acc'], strat['ndcg5'])
print(open('./text/apx_replace.md').read()[-1200:])
