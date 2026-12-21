#!/usr/bin/env python3
"""PTF v4 analysis. Strict outer-split audit; descriptive paired repeated-holdout analysis."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from data_loader import SPECS, load_dataset

MODELS=['elasticnet','knn','svr','xgb','mlp','tabicl']
MODEL_COLORS={'elasticnet':'#3B6FB6','knn':'#E28E2C','svr':'#3A8D70','xgb':'#C65353','mlp':'#8B6BB1','tabicl':'#293F75'}
MODEL_LABELS={'elasticnet':'ElasticNet','knn':'KNN','svr':'SVR','xgb':'XGBoost','mlp':'MLP','tabicl':'TabICL'}
KEY=['dataset','target','run']
TASK=['dataset','target']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='results/json'); p.add_argument('--output',default='results/paper')
    p.add_argument('--processed-dir',default='data/processed'); p.add_argument('--runs',type=int,default=20)
    p.add_argument('--datasets',nargs='+',default=list(SPECS)); p.add_argument('--models',nargs='+',default=MODELS)
    p.add_argument('--foundation',default='tabicl'); p.add_argument('--allow-partial',action='store_true')
    p.add_argument('--no-figures',action='store_true'); a=p.parse_args()
    out=Path(a.output)
    for sub in ['audit','tables','figures','supplementary']: (out/sub).mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
        'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'legend.fontsize':9,'figure.titlesize':14,'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#657080','axes.linewidth':0.8,
        'axes.labelcolor':'#263238','text.color':'#263238','xtick.color':'#45515E',
        'ytick.color':'#45515E','grid.color':'#D9E0E7','grid.linewidth':0.65,
        'savefig.facecolor':'white','figure.facecolor':'white',
    })
    def label(model): return MODEL_LABELS.get(model,str(model))
    def color(model): return MODEL_COLORS.get(model,'#667085')
    def table(df,name,sub='tables'):
        df.to_csv(out/sub/(name+'.csv'),index=False)
        if sub=='tables':
            (out/sub/(name+'.tex')).write_text(df.to_latex(index=False,float_format='%.4f',escape=True))
    def save(fig,name):
        fig.tight_layout(pad=1.2)
        for ext in ['png','pdf','svg']:
            fig.savefig(out/'figures'/f'{name}.{ext}',dpi=600,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    data={d:load_dataset(d,a.processed_dir) for d in a.datasets}
    expected={(d,t,r,m) for d in a.datasets for t in SPECS[d].targets for r in range(a.runs) for m in a.models}
    metric_checks=[]; rows=[]; errors=[]; seen=set(); splits={}; configs=set(); preds=[]; params=[]
    for f in sorted(Path(a.input).glob('*.json')):
        try:
            j=json.loads(f.read_text()); d,t,r,m=[j[k] for k in ['dataset','target','run','model']]; k=(d,t,r,m)
            if k not in expected: raise ValueError('unexpected task/run/model')
            if k in seen: raise ValueError('duplicate run')
            if j['schema_version']!='4.0': raise ValueError('unexpected schema')
            ds=data[d]; s=j['split']; tr=np.asarray(s['train_idx']); te=np.asarray(s['test_idx']); n=ds['n_rows']
            if any(x.ndim!=1 or x.dtype.kind not in 'iu' or len(x)==0 for x in [tr,te]): raise ValueError('invalid indices')
            if not np.array_equal(np.sort(np.r_[tr,te]),np.arange(n)): raise ValueError('split is not a disjoint partition')
            h=hashlib.sha256(tr.astype(np.int64).tobytes()+b'|'+te.astype(np.int64).tobytes()).hexdigest()
            if h!=s['hash'] or j['dataset_sha256']!=ds['file_sha256']: raise ValueError('provenance mismatch')
            groups=pd.util.hash_pandas_object(pd.DataFrame(ds['X']),index=False).to_numpy()
            if np.intersect1d(groups[tr],groups[te]).size: raise ValueError('repeated-X leakage')
            if (d,r) in splits and splits[d,r]!=h: raise ValueError('unpaired split')
            yt=np.asarray(j['y_true'],float); yp=np.asarray(j['y_pred'],float)
            observed=ds['Y'][te,ds['target_names'].index(t)]
            same_observed=yt.shape==observed.shape and np.allclose(yt,observed,rtol=1e-12,atol=1e-14)
            if yt.shape!=(len(te),) or yp.shape!=yt.shape or not np.isfinite(yp).all() or not same_observed: raise ValueError('invalid predictions or observations')
            e=yp-yt; sd=yt.std(); sp=yp.std(); rr=r2_score(yt,yp)
            vals=dict(r2=rr,rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e)),bias=e.mean())
            for metric,v in vals.items():
                stored=float(j['metrics'][metric])
                # sklearn versions can accumulate float32 predictions differently.
                # Absolute tolerance for dimensional errors follows the target scale.
                scale=1.0 if metric=='r2' else max(float(np.max(np.abs(yt))),float(np.max(np.abs(yp))),np.finfo(float).tiny)
                atol=1e-6*scale
                ok=bool(np.isfinite(stored) and np.isclose(v,stored,rtol=1e-5,atol=atol))
                metric_checks.append(dict(file=f.name,metric=metric,stored=stored,recomputed=v,absolute_difference=abs(v-stored),atol=atol,rtol=1e-5,accepted=ok))
                if not ok: raise ValueError(f'stored metric mismatch: {metric}; stored={stored:.17g}; recomputed={v:.17g}; abs_diff={abs(v-stored):.6g}; atol={atol:.6g}')
            corr=np.corrcoef(yt,yp)[0,1] if sd>0 and sp>0 else np.nan
            cfg=json.dumps(j['config'],sort_keys=True); timing=j['timing']; hpo=j.get('hpo') or {}
            row=dict(dataset=d,target=t,run=r,model=m,domain=ds['domain'],split_hash=h,n_train=len(tr),n_test=len(te),**vals,pearson_r=corr,nrmse=vals['rmse']/sd if sd else np.nan,nmae=vals['mae']/sd if sd else np.nan,std_ratio=sp/sd if sd else np.nan,centered_nrmse=np.sqrt(np.mean((e-e.mean())**2))/sd if sd else np.nan,**{x:timing[x] for x in ['fit_seconds','inference_seconds','total_seconds']},hpo_seconds=hpo.get('seconds',0))
            if any(not np.isfinite(row[x]) or row[x]<0 for x in ['fit_seconds','inference_seconds','total_seconds','hpo_seconds']): raise ValueError('invalid timing')
            rows.append(row); seen.add(k); splits[d,r]=h; configs.add(cfg)
            for name,value in j.get('best_hyperparameters',{}).items(): params.append(dict(dataset=d,target=t,run=r,model=m,parameter=name,value=value))
            if r==0: preds.append((d,t,m,yt,yp))
        except Exception as e: errors.append(dict(file=f.name,error=str(e)))
    table(pd.DataFrame(metric_checks,columns=['file','metric','stored','recomputed','absolute_difference','atol','rtol','accepted']),'metric_checks','audit')
    missing=expected-seen
    table(pd.DataFrame(errors,columns=['file','error']),'invalid_json','audit')
    table(pd.DataFrame(sorted(missing),columns=KEY+['model']),'missing_runs','audit')
    (out/'audit'/'status.json').write_text(json.dumps(dict(expected=len(expected),valid=len(rows),missing=len(missing),invalid=len(errors),configs=len(configs),outer_exact_X_audit=True,inner_and_early_stopping_audit='not available in v4 JSON'),indent=2))
    if errors or len(configs)!=1 or (missing and not a.allow_partial): raise SystemExit(f'Audit failed: expected={len(expected)}, valid={len(rows)}, missing={len(missing)}, invalid={len(errors)}, configs={len(configs)}; inspect {out / "audit"}')
    df=pd.DataFrame(rows); counts=df.groupby(KEY).model.transform('size'); df=df[counts==len(a.models)].copy()
    if df.empty: raise SystemExit('No complete paired blocks')
    table(df,'metrics_by_run'); table(pd.DataFrame(params),'best_hyperparameters','supplementary')
    df['rank_r2']=df.groupby(KEY).r2.rank(ascending=False); df['win_share']=df.groupby(KEY).r2.transform('max').eq(df.r2).astype(float); df['win_share']/=df.groupby(KEY).win_share.transform('sum')
    # Rank-based composite, equal weights; secondary only (correlated metrics).
    df['pi']=np.mean([1-(df.groupby(KEY)[metric].rank(ascending=asc)-1)/max(1,len(a.models)-1) for metric,asc in [('r2',False),('mae',True)]],axis=0)
    metrics=['r2','rmse','mae','bias','pearson_r','nrmse','nmae','rank_r2','win_share','pi','total_seconds','hpo_seconds','fit_seconds','inference_seconds']
    summary=df.groupby(TASK+['model'])[metrics].agg(['mean','std','median','count']); summary.columns=['_'.join(x) for x in summary.columns]; summary=summary.reset_index(); table(summary,'metrics_by_target')
    task=df.groupby(TASK+['model'])[['r2','nrmse','nmae','rank_r2','win_share','pi','total_seconds']].mean().reset_index()
    dataset=task.groupby(['dataset','model']).mean(numeric_only=True).reset_index(); table(dataset,'macro_by_dataset')
    macro=task.groupby('model').mean(numeric_only=True).reset_index().sort_values('r2',ascending=False); table(macro,'macro_by_target'); table(dataset.groupby('model').mean(numeric_only=True).reset_index(),'macro_equal_dataset')
    table(df.groupby('model')[['total_seconds','hpo_seconds','fit_seconds','inference_seconds']].agg(['mean','std','median','min','max','count']).pipe(lambda x:x.set_axis(['_'.join(c) for c in x.columns],axis=1)).reset_index(),'computational_cost')
    comps=[]
    for (d,t),g in df.groupby(TASK):
        z=g.pivot(index='run',columns='model',values='r2')
        if a.foundation not in z: continue
        ratio=(g.drop_duplicates('run').n_test/g.drop_duplicates('run').n_train).mean()
        for b in z.columns.drop(a.foundation):
            delta=z[a.foundation]-z[b]; n=len(delta); mean=delta.mean(); sd=delta.std(); se=sd*np.sqrt(1/n+ratio) if n>1 else np.nan
            # Nadeau-Bengio style approximate correction; not exact for grouped holdouts.
            q=stats.t.ppf(.975,n-1) if n>1 else np.nan
            pval=2*stats.t.sf(abs(mean/se),n-1) if n>1 and se>0 else np.nan
            nz=delta[delta!=0]; ranks=stats.rankdata(abs(nz)); rb=np.sum(ranks*np.sign(nz))/sum(ranks) if len(nz) else 0
            comps.append(dict(dataset=d,target=t,baseline=b,n=n,mean_delta_r2=mean,median_delta_r2=delta.median(),sd_delta=sd,corrected_ci_low=mean-q*se,corrected_ci_high=mean+q*se,p_corrected_approx=pval,wins=sum(delta>0),ties=sum(delta==0),losses=sum(delta<0),rank_biserial=rb))
    cp=pd.DataFrame(comps)
    if not cp.empty:
        cp['p_holm_all']=np.nan; ix=cp.p_corrected_approx.dropna().sort_values().index; pv=cp.loc[ix,'p_corrected_approx'].to_numpy(); cp.loc[ix,'p_holm_all']=np.minimum(1,np.maximum.accumulate(pv*np.arange(len(pv),0,-1))) if len(pv) else []
        table(cp,'paired_effects')
    pareto=macro.copy(); pareto['pareto']=[not any((macro.r2>=r.r2)&(macro.total_seconds<=r.total_seconds)&((macro.r2>r.r2)|(macro.total_seconds<r.total_seconds))) for r in macro.itertuples()]; table(pareto,'pareto_accuracy_cost')
    if not a.no_figures:
        for metric,title,ylabel in [('r2','Predictive performance by model','Test-set R²'),('rank_r2','Task-wise model ranking','Mean rank (lower is better)'),('pi','Composite rank score','Rank score'),('total_seconds','Computational cost','Total time per task (s)')]:
            fig,ax=plt.subplots(figsize=(8,4.8))
            values=[df.loc[df.model==m,metric].dropna().to_numpy() for m in a.models]
            bp=ax.boxplot(values,tick_labels=[label(m) for m in a.models],patch_artist=True,showfliers=False,medianprops={'color':'#202833','linewidth':1.5},whiskerprops={'color':'#7B8794'},capprops={'color':'#7B8794'})
            for patch,m in zip(bp['boxes'],a.models): patch.set_facecolor(color(m)); patch.set_alpha(.78); patch.set_edgecolor(color(m))
            ax.set_title(title,loc='left',fontweight='bold',pad=12); ax.set_ylabel(ylabel); ax.grid(axis='y',zorder=0); ax.set_axisbelow(True)
            if metric=='total_seconds': ax.set_yscale('log')
            save(fig,'distribution_'+metric)
        fig,ax=plt.subplots(figsize=(7.6,5.4))
        for r in macro.itertuples():
            ax.scatter(r.total_seconds,r.r2,s=78,color=color(r.model),edgecolor='white',linewidth=1.1,zorder=3)
            ax.annotate(label(r.model),(r.total_seconds,r.r2),xytext=(7,5),textcoords='offset points',fontsize=9,fontweight='normal')
        ax.set_xscale('log'); ax.set_xlabel('Mean total time per task (s; log scale)'); ax.set_ylabel('Macro-averaged test R²')
        ax.set_title('Accuracy–computation trade-off',loc='left',fontweight='bold',pad=12); ax.grid(True,which='major',axis='both'); ax.set_axisbelow(True)
        save(fig,'accuracy_cost')
        for d,g in task.groupby('dataset'):
            mat=g.pivot(index='target',columns='model',values='r2').reindex(columns=a.models)
            fig,ax=plt.subplots(figsize=(8.5,max(3.6,.52*len(mat))))
            im=ax.imshow(mat,aspect='auto',cmap='YlGnBu',interpolation='nearest')
            ax.set_xticks(range(len(mat.columns)),[label(m) for m in mat.columns],rotation=25,ha='right')
            ax.set_yticks(range(len(mat)),mat.index); ax.tick_params(length=0)
            ax.set_title(f'Mean test R² by target — {d.title()}',loc='left',fontweight='bold',pad=12)
            ax.set_xlabel('Model'); ax.set_ylabel('Target')
            for i in range(len(mat)):
                for j in range(len(mat.columns)):
                    value=mat.iloc[i,j]
                    if pd.notna(value): ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=8,color='white' if value>mat.max().max()*.72 else '#24313D')
            cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045); cb.set_label('Mean test R²'); cb.outline.set_linewidth(.6)
            save(fig,'heatmap_'+d)
        for (d,t),g in df.groupby(TASK):
            name=re.sub(r'[^\w.-]','_',d+'_'+t)
            fig,ax=plt.subplots(figsize=(6.5,5.6),subplot_kw={'projection':'polar'})
            ax.set_thetamin(0); ax.set_thetamax(180); ax.set_theta_zero_location('E'); ax.set_ylim(0,max(1.5,float(g.std_ratio.max())*1.12))
            ax.plot(0,1,marker='*',markersize=12,color='#202833',label='Observed reference',zorder=4)
            for m,h in g.groupby('model'):
                ax.scatter(np.arccos(np.clip(h.pearson_r,-1,1)),h.std_ratio,label=label(m),s=48,color=color(m),alpha=.82,edgecolor='white',linewidth=.5,zorder=3)
            ax.set_title(f'Normalized Taylor diagram — {d.title()} / {t}',loc='left',fontweight='bold',pad=18)
            ax.set_rlabel_position(135); ax.grid(color='#D9E0E7',linewidth=.7)
            ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1.02,1.05))
            save(fig,'taylor_'+name)
            points=[x for x in preds if x[:2]==(d,t) and ((df.dataset==d)&(df.target==t)&(df.run==0)&(df.model==x[2])).any()]
            if points:
                fig,ax=plt.subplots(figsize=(6.2,5.8)); lo=min(min(x[3].min(),x[4].min()) for x in points); hi=max(max(x[3].max(),x[4].max()) for x in points); pad=.04*(hi-lo or 1); lo-=pad; hi+=pad
                for _,_,m,y,pred in points: ax.scatter(y,pred,s=25,alpha=.68,label=label(m),color=color(m),edgecolor='white',linewidth=.25)
                ax.plot([lo,hi],[lo,hi],linestyle='--',color='#303A46',linewidth=1.2,label='1:1 reference')
                ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Observed value',ylabel='Predicted value',title=f'Observed vs. predicted — {d.title()} / {t} (split 00)')
                ax.set_aspect('equal',adjustable='box'); ax.grid(True); ax.legend(frameon=False,fontsize=8,loc='best'); ax.set_axisbelow(True)
                save(fig,'observed_'+name)
        if not cp.empty:
            for b,g in cp.groupby('baseline'):
                g=g.sort_values('mean_delta_r2').reset_index(drop=True); fig,ax=plt.subplots(figsize=(8.2,max(4.5,.28*len(g))))
                y=np.arange(len(g)); valid=g.corrected_ci_low.notna()
                ax.axvline(0,color='#59636E',linewidth=1,linestyle='--',zorder=1)
                ax.errorbar(g.loc[valid,'mean_delta_r2'],y[valid],xerr=[g.loc[valid,'mean_delta_r2']-g.loc[valid,'corrected_ci_low'],g.loc[valid,'corrected_ci_high']-g.loc[valid,'mean_delta_r2']],fmt='o',markersize=4.5,color='#315A8A',ecolor='#8A9AAF',elinewidth=1,capsize=2,zorder=3)
                ax.set_yticks(y,[f'{r.dataset} / {r.target}' for r in g.itertuples()]); ax.set_xlabel(f'ΔR² (TabICL − {label(b)})'); ax.set_title(f'Paired differences by task vs. {label(b)}',loc='left',fontweight='bold',pad=12)
                ax.grid(axis='x'); ax.set_axisbelow(True); save(fig,'forest_'+b)
        if params:
            pp=pd.DataFrame(params)
            for (m,param),g in pp.groupby(['model','parameter']):
                fig,ax=plt.subplots(figsize=(6.5,4.6)); v=pd.to_numeric(g.value,errors='coerce')
                if v.notna().all() and v.nunique()>7:
                    ax.hist(v,bins='auto',color=color(m),edgecolor='white',alpha=.88); ax.set_ylabel('Frequency'); ax.set_xlabel(param)
                else:
                    counts=g.value.astype(str).value_counts().sort_values(ascending=True); ax.barh(counts.index,counts.values,color=color(m),alpha=.85); ax.set_xlabel('Frequency'); ax.set_ylabel(param); ax.grid(axis='x')
                ax.set_title(f'Optimized hyperparameter — {label(m)} / {param}',loc='left',fontweight='bold',pad=12); ax.set_axisbelow(True)
                save(fig,'hpo_'+re.sub(r'[^\w.-]','_',m+'_'+param))
        (out/'figures'/'include_figures.tex').write_text('\n'.join('\\includegraphics[width=0.9\\linewidth]{figures/'+f.name+'}' for f in sorted((out/'figures').glob('*.pdf'))))
    print(f'Valid JSON: {len(rows)} | paired records: {len(df)} | outputs: {out}')
    print(macro.to_string(index=False))
if __name__=='__main__': main()
