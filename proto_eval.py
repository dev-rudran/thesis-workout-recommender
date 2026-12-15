"""Validation of the prototype recommender on the independent NHANES 2005-2006 cycle + example outputs."""
import json, sys, numpy as np, pandas as pd, warnings
sys.path.insert(0, './code'); sys.argv = ['x']
warnings.filterwarnings('ignore')
exec(open('./code/nh_eval3.py').read().split('# ---------------- held-out test set')[0])
from workout_recommender import WorkoutRecommender, SAFETY_RULES, HIGH_IMPACT

rec = WorkoutRecommender().fit(df)
assert rec.classes_ == CLASSES
R = {}
Pp = popularity_proba(df, y, ext)
P0 = rec.rank_matrix(ext)
H = ext[[c for c in SAFETY_RULES if c in ext]]
P1 = rec.rank_matrix(ext, H)
R['proto_no_rules'] = metrics(y_ext, P0, REL_EXT)
R['proto_rules'] = metrics(y_ext, np.clip(P1, 1e-9, None) / np.clip(P1, 1e-9, None).sum(1, keepdims=True), REL_EXT)
R['popularity'] = metrics(y_ext, Pp, REL_EXT)
R['departures'] = departures(y_ext, P0, Pp, REL_EXT)

# paired bootstrap: prototype vs popularity on the external cycle
rng = np.random.default_rng(1); diffs = {k: [] for k in ['hit3', 'mrr', 'ndcg5', 'anyhit3', 'logloss', 'mcc']}
for _ in range(1000):
    i = rng.integers(0, len(y_ext), len(y_ext))
    a = metrics(y_ext[i], P0[i], REL_EXT[i]); b = metrics(y_ext[i], Pp[i], REL_EXT[i])
    for k in diffs: diffs[k].append(a[k] - b[k])
R['paired_bootstrap_vs_pop'] = {k: {'diff': float(np.mean(v)), 'ci': [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                                for k, v in diffs.items()}

# safety rules: how often they apply and what they change
flag = np.zeros(len(ext), bool)
for f, (avoid, _) in SAFETY_RULES.items():
    if f in ext: flag |= (ext[f].values == 1)
top3_0 = np.argsort(-P0, 1)[:, :3]; top3_1 = np.argsort(-P1, 1)[:, :3]
hi = [CLASSES.index(w) for w in HIGH_IMPACT]
R['safety'] = {'share_with_any_flag': float(flag.mean()),
               'share_top3_changed': float((np.sort(top3_0, 1) != np.sort(top3_1, 1)).any(1).mean()),
               'share_high_impact_in_top3_flagged_before': float(np.isin(top3_0[(ext.Walking_difficulty.values == 1) | (ext.Arthritis.values == 1)], hi).any(1).mean()),
               'n_mobility_flag': int(((ext.Walking_difficulty.values == 1) | (ext.Arthritis.values == 1)).sum())}

# explanation fidelity: sum of contributions + reference log-odds equals the model's log-odds
X = rec._prepare(ext.head(200).to_dict('records'))
Z = rec.model.named_steps['pre'].transform(X); clf = rec.model.named_steps['clf']
err = []
for w in CLASSES:
    j = CLASSES.index(w); ex = rec.explain(X, w).sum(1).values
    logit = Z @ clf.coef_[j] + clf.intercept_[j]; ref = rec.background_mean_ @ clf.coef_[j] + clf.intercept_[j]
    err.append(np.abs(ex + ref - logit).max())
R['explanation_max_abs_error'] = float(max(err))

# example users (personas) from the external cycle
P = {
 'A': ({'Age': 24, 'Gender': 'Male', 'Height_cm': 181, 'Weight_kg': 79, 'Weight_goal': 'Maintain', 'Tried_lose_weight': 0,
        'Daily_activity': 2, 'Activity_vs_peers': 'More'}, {}),
 'B': ({'Age': 34, 'Gender': 'Female', 'Height_cm': 164, 'Weight_kg': 78, 'Weight_goal': 'Lose', 'Tried_lose_weight': 1,
        'Daily_activity': 2, 'Activity_vs_peers': 'Same'}, {}),
 'C': ({'Age': 68, 'Gender': 'Female', 'Height_cm': 160, 'Weight_kg': 72, 'Weight_goal': 'Lose', 'Tried_lose_weight': 0,
        'Daily_activity': 1, 'Activity_vs_peers': 'Less'}, {'Arthritis': 1, 'Diabetes': 1}),
 'D': ({'Age': 45, 'Gender': 'Male', 'Height_cm': 176, 'Weight_kg': 70, 'Weight_goal': 'Gain', 'Tried_lose_weight': 0,
        'Daily_activity': 3, 'Activity_vs_peers': 'More'}, {}),
}
R['examples'] = {k: {'profile': p, 'health': h, **rec.recommend(p, h)} for k, (p, h) in P.items()}
json.dump(R, open(S + 'proto_eval.json', 'w'), indent=1, default=float)
for k in ['proto_no_rules', 'proto_rules', 'popularity']:
    print(k, {m: round(R[k][m], 4) for m in ['acc', 'mcc', 'hit3', 'mrr', 'ndcg5', 'anyhit3', 'logloss', 'cov1', 'cov3']})
print(json.dumps({k: R[k] for k in ['departures', 'paired_bootstrap_vs_pop', 'safety', 'explanation_max_abs_error']}, indent=1))
for k, v in R['examples'].items():
    print(k, [(i['workout'], round(i['probability'], 2), i['reasons']) for i in v['recommendations']], v['safety_notes'])
