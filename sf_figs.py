import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S='./'; R=json.load(open(S+'sf_robustness.json'))
C={'kNN':'#2a78d6','Random Forest':'#eb6834','XGBoost':'#1baf7a','MLP':'#6250d6'}; M={'kNN':'o','Random Forest':'s','XGBoost':'^','MLP':'D'}
INK,MUTED,GRID='#0b0b0b','#52514e','#e6e5e0'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False})
rates=[0.0,0.05,0.10,0.20,0.30]
fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
for ax,key,title in [(axes[0],'acc','Accuracy against noisy test labels'),(axes[1],'acc_clean','Accuracy against original (clean) test labels')]:
    if key=='acc': ax.plot(rates,[1-r for r in rates],ls='--',color=MUTED,lw=1.2,label='Ceiling (1 - noise rate)')
    for m in C:
        v=[R['noise'][f'full|{r}|{m}'][key][0] for r in rates]; e=[R['noise'][f'full|{r}|{m}'][key][1] for r in rates]
        ax.errorbar([r*100 for r in rates] if False else rates,v,yerr=e,color=C[m],marker=M[m],ms=6,lw=2,capsize=3,label=m)
    ax.set_title(title,fontsize=10,color=INK); ax.set_xlabel('Share of labels replaced (noise rate)')
    ax.set_xticks(rates); ax.set_xticklabels([f'{int(r*100)}%' for r in rates]); ax.yaxis.grid(True,color=GRID); ax.set_axisbelow(True)
axes[0].set_ylabel('Accuracy'); axes[0].set_ylim(0.5,1.02); axes[0].legend(frameon=False,fontsize=8.5,loc='lower left')
plt.tight_layout(); plt.savefig(S+'figs/fig_sf_noise.png',dpi=200); plt.close(); print('ok')
