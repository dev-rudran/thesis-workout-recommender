import pickle, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S='./'
d=pickle.load(open(S+'shap_data.pkl','rb')); fi=d['feature_importance'].sort_values()
BLUE,INK,MUTED,GRID='#2a78d6','#0b0b0b','#52514e','#e6e5e0'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.5,4.2)); names=[n.replace('_',' ') for n in fi.index]
ax.barh(names,fi.values,color=BLUE,height=0.6)
for i,v in enumerate(fi.values): ax.text(v+0.02,i,f'{v:.4f}',va='center',fontsize=8.5,color=INK)
ax.set_xlabel('Mean |SHAP value| (averaged over test records and classes)'); ax.xaxis.grid(True,color=GRID); ax.set_axisbelow(True); ax.set_xlim(0,fi.max()*1.18)
plt.tight_layout(); plt.savefig(S+'figs/fig_sf_shap_global.png',dpi=200); plt.close()
print(fi.sort_values(ascending=False).round(4).to_dict())
