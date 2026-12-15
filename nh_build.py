"""Build the NHANES 1999-2004 workout dataset.
One row per adult (20+) who reported at least one exercise activity in the past 30 days.
Target: workout category with the most minutes (times x duration).
Relevance: share of the person's exercise minutes per category (for graded NDCG).
Outputs nhanes_workout.csv, nhanes_relevance.csv, nhanes_build_log.json"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
import sys
S = './'
D = S + 'raw/'
r = lambda n: pd.read_sas(D + n + '.xpt', format='xport')
EXT = len(sys.argv) > 1 and sys.argv[1] == 'external'
CYCLES = {'_D': '2005-2006'} if EXT else {'': '1999-2000', '_B': '2001-2002', '_C': '2003-2004'}
TAG = '_ext' if EXT else ''

CAT_MAP = {
    'Walking & hiking': [42, 20],
    'Running & jogging': [23, 29],
    'Cycling': [13],
    'Cardio machines': [40, 36, 28, 58],
    'Strength training': [43, 25, 30],
    'Aerobics & dance': [10, 15, 56],
    'Stretching & yoga': [37, 55],
    'Swimming & water': [38, 24, 60],
    'Team sports': [11, 12, 17, 21, 34, 35, 41, 57],
    'Racquet & combat': [26, 39, 50, 53, 54],
    'Outdoor recreation': [14, 19, 27, 31, 32, 33, 51, 52, 59, 61],
}
NON_EXERCISE = [16, 18, 22, 44, 71]  # fishing, gardening, hunting, yard work, other
code2cat = {c: k for k, v in CAT_MAP.items() for c in v}

def yn(s):  # NHANES 1 = yes, 2 = no, 7/9 = refused/don't know
    return s.map({1: 1, 2: 0})

log = {}; rows = []; rels = []
for suf, label in CYCLES.items():
    de = r('DEMO' + suf)[['SEQN', 'RIAGENDR', 'RIDAGEYR']]
    de = de[de.RIDAGEYR >= 20]
    bm = r('BMX' + suf)[['SEQN', 'BMXWT', 'BMXHT', 'BMXBMI']]
    wh = r('WHQ' + suf); goalcol = 'WHQ040' if 'WHQ040' in wh else 'WHD040'
    intcol = 'WHQ060' if 'WHQ060' in wh else 'WHD060'
    wh = wh[['SEQN', goalcol, 'WHQ070', intcol]].rename(columns={goalcol: 'GOAL', intcol: 'INTENT'})
    pq_ = r('PAQ' + suf)[['SEQN', 'PAQ180', 'PAQ520']]
    mc = r('MCQ' + suf)[['SEQN', 'MCQ010', 'MCQ160A', 'MCQ160B', 'MCQ160C', 'MCQ160D', 'MCQ160E', 'MCQ160F', 'MCQ160G', 'MCQ160K']]
    di = r('DIQ' + suf)[['SEQN', 'DIQ010']]; bp = r('BPQ' + suf)[['SEQN', 'BPQ020']]
    try: mp = r('MPQ' + suf)[['SEQN', 'MPQ010', 'MPQ060', 'MPQ070']]
    except FileNotFoundError: mp = pd.DataFrame({'SEQN': de.SEQN, 'MPQ010': np.nan, 'MPQ060': np.nan, 'MPQ070': np.nan})  # pain items not collected in 2005-2006
    pf = r('PFQ' + suf); p6 = 'PFQ060' if 'PFQ060B' in pf else 'PFQ061'
    wk = 'PFQ049' if 'PFQ049' in pf else 'PFQ048'; eq = 'PFQ054' if 'PFQ054' in pf else 'PFQ055'
    pf = pf[['SEQN', 'PFQ059', wk, eq, p6 + 'B', p6 + 'D', p6 + 'E']].rename(
        columns={p6 + 'B': 'WALK', p6 + 'D': 'STOOP', p6 + 'E': 'LIFT', wk: 'LIMWORK', eq: 'EQUIP'})
    pa = r('PAQIAF' + suf)
    pa = pa[pa.PADACTIV.isin(code2cat.keys())].copy()
    pa['minutes'] = pa.PADTIMES * pa.PADDURAT
    pa = pa.dropna(subset=['minutes'])
    pa['cat'] = pa.PADACTIV.map(code2cat)
    cm = pa.groupby(['SEQN', 'cat']).agg(minutes=('minutes', 'sum'), times=('PADTIMES', 'sum')).reset_index()
    cm = cm.sort_values(['SEQN', 'minutes', 'times'], ascending=[True, False, False])
    prim = cm.groupby('SEQN').head(1)[['SEQN', 'cat']].rename(columns={'cat': 'Workout'})
    nact = cm.groupby('SEQN').cat.nunique().rename('n_categories')
    tot = cm.groupby('SEQN').minutes.sum().rename('tot')
    rel = cm.merge(tot, on='SEQN'); rel['share'] = rel.minutes / rel.tot
    rel = rel.pivot_table(index='SEQN', columns='cat', values='share', fill_value=0).reset_index()

    x = de.merge(prim, on='SEQN').merge(nact, on='SEQN')
    for t in [bm, wh, pq_, mc, di, bp, mp, pf]:
        x = x.merge(t, on='SEQN', how='left')
    x['Cycle'] = label
    log[label] = {'adults20': int(len(de)), 'with_exercise': int(len(x))}
    rows.append(x); rels.append(rel[rel.SEQN.isin(x.SEQN)])

x = pd.concat(rows, ignore_index=True); rel = pd.concat(rels, ignore_index=True).fillna(0)

out = pd.DataFrame({'SEQN': x.SEQN.astype(int), 'Cycle': x.Cycle})
out['Age'] = x.RIDAGEYR
out['Gender'] = x.RIAGENDR.map({1: 'Male', 2: 'Female'})
out['Height_cm'] = x.BMXHT; out['Weight_kg'] = x.BMXWT; out['BMI'] = x.BMXBMI
out['Weight_goal'] = x.GOAL.map({1: 'Gain', 2: 'Lose', 3: 'Maintain'})
# WHQ070 is skipped for people whose weight change in the past year was intentional (WHQ060 = 1); they go
# straight to the weight-loss methods block, so they did try to lose weight
out['Tried_lose_weight'] = yn(x.WHQ070).where(~(x.WHQ070.isna() & (x.INTENT == 1)), 1)
out['Daily_activity'] = x.PAQ180.where(x.PAQ180.isin([1, 2, 3, 4]))   # 1 sits .. 4 heavy work
out['Activity_vs_peers'] = x.PAQ520.map({1: 'More', 2: 'Less', 3: 'Same'})
out['Arthritis'] = yn(x.MCQ160A)
out['Heart_condition'] = x[['MCQ160B', 'MCQ160C', 'MCQ160D', 'MCQ160E']].apply(lambda c: yn(c)).max(axis=1)
out['Stroke'] = yn(x.MCQ160F)
out['Asthma'] = yn(x.MCQ010)
out['Lung_disease'] = x[['MCQ160G', 'MCQ160K']].apply(lambda c: yn(c)).max(axis=1)
out['Diabetes'] = x.DIQ010.map({1: 1, 2: 0, 3: 1})   # 3 = borderline, grouped with yes
out['Hypertension'] = yn(x.BPQ020)
out['Joint_pain'] = yn(x.MPQ010); out['Neck_pain'] = yn(x.MPQ060); out['Low_back_pain'] = yn(x.MPQ070)
# PFQ059 is only asked if the earlier limitation items were all 'no'; combine them
lim = pd.concat([yn(x.LIMWORK), yn(x.EQUIP), yn(x.PFQ059)], axis=1)
out['Any_limitation'] = np.where(lim.eq(1).any(axis=1), 1, np.where(lim.eq(0).any(axis=1), 0, np.nan))
# functional difficulty: 1 = no difficulty, 2-4 = some/much/unable; skipped (not asked: no limitation) -> 0
for c, n in [('WALK', 'Walking_difficulty'), ('STOOP', 'Stooping_difficulty'), ('LIFT', 'Lifting_difficulty')]:
    v = x[c]; d = np.where(v.isin([2, 3, 4]), 1, np.where(v.isin([1, 5]) | v.isna(), 0, np.nan))
    if c == 'WALK':   # users of walking equipment skip the walking item: they have walking difficulty
        d = np.where(x.EQUIP == 1, 1, d)
    out[n] = d
out['n_categories'] = x.n_categories
out['Workout'] = x.Workout

log['total'] = int(len(out))
log['class_counts'] = out.Workout.value_counts().to_dict()
log['missing'] = out.isna().sum()[out.isna().sum() > 0].to_dict()
log['multi_category_share'] = float((out.n_categories > 1).mean())
log['mean_categories'] = float(out.n_categories.mean())
out.to_csv(S + 'nhanes_workout' + TAG + '.csv', index=False)
rel.to_csv(S + 'nhanes_relevance' + TAG + '.csv', index=False)
json.dump(log, open(S + 'nhanes_build_log' + TAG + '.json', 'w'), indent=1, default=float)
print(json.dumps(log, indent=1, default=float))
print(out.describe(include='all').T.iloc[:, :6])
