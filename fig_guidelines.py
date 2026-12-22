"""Figure 4.3: the guidelines G1-G7 (Table 4.1) as a sequence of decisions."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

plt.rcParams.update({'font.family': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'font.size': 10})
fig, ax = plt.subplots(figsize=(6.3, 8.6))
ax.set_xlim(0, 10); ax.set_ylim(-0.6, 13.4); ax.axis('off')
LW = 0.9


def box(x, y, w, h, text, rounded=False, size=10):
    style = 'round,pad=0,rounding_size=0.35' if rounded else 'square,pad=0'
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style, fc='white', ec='black', lw=LW))
    ax.text(x, y, text, ha='center', va='center', fontsize=size, linespacing=1.25)


def diamond(x, y, w, h, text, size=10):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                         fc='#efefef', ec='black', lw=LW))
    ax.text(x, y, text, ha='center', va='center', fontsize=size, linespacing=1.2)


def arrow(p, q, label=None, lx=0.12, ly=0.0, ha='left'):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', lw=LW, color='black', mutation_scale=10,
                                                     shrinkA=0, shrinkB=0))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=9, style='italic', ha=ha, va='center')


def line(*pts):
    xs, ys = zip(*pts); ax.plot(xs, ys, color='black', lw=LW)


X = 4.3
box(X, 12.95, 4.4, 0.6, 'Profile data with workout labels', rounded=True)
arrow((X, 12.65), (X, 12.2))
diamond(X, 11.45, 5.2, 1.5, 'G1. Can a fixed rule or a shallow\ntree reproduce the labels?')
arrow((X + 2.6, 11.45), (7.6, 11.45), 'yes', lx=0, ly=0.18, ha='center')
box(8.8, 11.45, 2.4, 1.15, 'Labels follow a rule:\nnothing to learn\n(SmartFit)', size=9)
arrow((X, 10.7), (X, 10.2), 'no: observed behaviour (NHANES)')

box(X, 9.75, 6.4, 0.9, 'G2. Popularity baseline: most common workout\nper age band and gender')
arrow((X, 9.3), (X, 8.95))
box(X, 8.3, 7.6, 1.3, 'G3. Measures by output form: single label – MCC, kappa,\nmacro F1; shortlist – hit rate at 3, MRR, NDCG;\n'
                      'probabilities – log-loss, Brier score, ECE; coverage')
arrow((X, 7.65), (X, 7.3))
box(X, 6.7, 7.6, 1.2, 'G4. Short onboarding form: age, gender, height, weight,\nweight goal, weight-loss attempt, two activity questions;\n'
                      'health conditions used as safety rules')
arrow((X, 6.1), (X, 5.75))
diamond(X, 5.1, 4.2, 1.3, 'G5. Which output\nis required?')
line((X - 2.1, 5.1), (1.35, 5.1)); arrow((1.35, 5.1), (1.35, 4.5), 'single label', lx=-0.12, ha='right')
line((X + 2.1, 5.1), (7.25, 5.1)); arrow((7.25, 5.1), (7.25, 4.5), 'ranked shortlist', lx=0.12)
box(1.35, 4.1, 2.5, 0.8, 'Tree ensemble\n(RF, XGBoost)')
box(7.25, 4.1, 2.5, 0.8, 'Logistic\nregression')
line((1.35, 3.7), (1.35, 3.4), (7.25, 3.4), (7.25, 3.7)); arrow((X, 3.4), (X, 3.05))
diamond(X, 2.45, 4.2, 1.2, 'G6. Who reads the\nexplanation?')
line((X - 2.1, 2.45), (1.35, 2.45)); arrow((1.35, 2.45), (1.35, 1.95))
line((X + 2.1, 2.45), (7.25, 2.45)); arrow((7.25, 2.45), (7.25, 1.95))
arrow((X, 1.85), (X, 1.65))
box(1.35, 1.45, 2.5, 1.0, 'Developer:\nglobal SHAP\nbar chart', size=9)
box(X, 1.25, 2.5, 0.8, 'Analyst, expert:\nbeeswarm per workout', size=9)
box(7.25, 1.45, 2.5, 1.0, 'End user: reason from\nthe two strongest\nstable features', size=9)
line((1.35, 0.95), (1.35, 0.7)); line((7.25, 0.95), (7.25, 0.7)); line((X, 0.85), (X, 0.7))
line((1.35, 0.7), (7.25, 0.7)); arrow((X, 0.7), (X, 0.45))
box(X, 0.05, 7.6, 0.8, 'G7. Top-3 shortlist with reasons and safety notes, presented as\n"what similar people do", not as an optimal prescription')
os.makedirs('./figs', exist_ok=True)
fig.savefig('./figs/fig_guidelines.png', dpi=250, bbox_inches='tight', pad_inches=0.05)
print('saved')
