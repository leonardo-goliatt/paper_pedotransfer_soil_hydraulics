#!/usr/bin/env python3
"""Central figure: delta R2 by target against best baseline, 95% CI.

Usage, from the repository root:
    python3 scripts/plot_delta_r2_forest.py
"""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ret=pd.read_csv('papers/01_depth_failure_retention/results/tabicl_retention/metrics_by_run.csv')
cond=pd.read_csv('papers/02_foundation_conductivity/results/tabicl_conductivity/metrics_by_run.csv')
df=pd.concat([ret,cond],ignore_index=True)
print(df.columns.tolist())
rows=[]
for (ds,tg),g in df.groupby(['dataset','target']):
    piv=g.pivot_table(index='seed',columns='model',values='R2')
    base=piv.drop(columns=['TabICL']).mean().idxmax()
    delta=piv['TabICL']-piv[base]
    rng=np.random.default_rng(0)
    boots=[rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(2000)]
    rows.append(dict(dataset=ds,target=tg,baseline=base,delta=delta.mean(),
                     lo=np.percentile(boots,2.5),hi=np.percentile(boots,97.5),
                     wins=int((delta>0).sum())))
out=pd.DataFrame(rows).sort_values(['dataset','delta'])
out.to_csv('papers/03_merged_foundation_pedotransfer/analysis/table_delta_r2_by_target.csv',index=False)
print(out.to_string())
fig,ax=plt.subplots(figsize=(8,10))
y=np.arange(len(out))
colors={'Amazon':'#1b7837','Brazil':'#2166ac','Denmark':'#b2182b','K10':'#762a83','Ks':'#9970ab','Ksat':'#e08214'}
for i,r in enumerate(out.itertuples()):
    ax.errorbar(r.delta,i,xerr=[[r.delta-r.lo],[r.hi-r.delta]],fmt='o',
                color=colors.get(r.dataset,'k'),capsize=3)
ax.axvline(0,color='k',lw=1)
ax.set_yticks(y); ax.set_yticklabels([f"{r.dataset} {r.target} vs {r.baseline}" for r in out.itertuples()],fontsize=8)
ax.set_xlabel(r'$\Delta R^2$ = $R^2$(TabICL) - $R^2$(best baseline), 95% CI')
ax.set_title('worse  <-  0  ->  better')
ax.grid(axis='x',alpha=.3)
fig.tight_layout(); fig.savefig('papers/03_merged_foundation_pedotransfer/analysis/delta_r2_forest.png',dpi=300)
fig.savefig('papers/03_merged_foundation_pedotransfer/analysis/delta_r2_forest.pdf')
print('fig ok')
