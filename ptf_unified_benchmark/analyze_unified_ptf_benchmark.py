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
KEY=['dataset','target','run']
TASK=['dataset','target']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='results_v4/json'); p.add_argument('--output',default='results_v4/paper')
    p.add_argument('--processed-dir',default='data/processed'); p.add_argument('--runs',type=int,default=20)
    p.add_argument('--datasets',nargs='+',default=list(SPECS)); p.add_argument('--models',nargs='+',default=MODELS)
    p.add_argument('--foundation',default='tabicl'); p.add_argument('--allow-partial',action='store_true')
    p.add_argument('--no-figures',action='store_true'); a=p.parse_args()
    out=Path(a.output)
    for sub in ['audit','tables','figures','supplementary']: (out/sub).mkdir(parents=True,exist_ok=True)
    def table(df,name,sub='tables'):
        df.to_csv(out/sub/(name+'.csv'),index=False)
        if sub=='tables':
            (out/sub/(name+'.tex')).write_text(df.to_latex(index=False,float_format='%.4f',escape=True))
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf','svg']: fig.savefig(out/'figures'/f'{name}.{ext}',dpi=300,bbox_inches='tight')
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
            if yt.shape!=(len(te),) or yp.shape!=yt.shape or not np.isfinite(yp).all() or not np.array_equal(yt,ds['Y'][te,ds['target_names'].index(t)]): raise ValueError('invalid predictions or observations')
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
        for metric in ['r2','rank_r2','pi','total_seconds']:
            fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([df.loc[df.model==m,metric] for m in a.models],tick_labels=a.models); ax.set_ylabel(metric); ax.tick_params(axis='x',rotation=30); save(fig,'distribution_'+metric)
        fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(macro.total_seconds,macro.r2)
        for r in macro.itertuples(): ax.annotate(r.model,(r.total_seconds,r.r2),xytext=(4,4),textcoords='offset points')
        ax.set(xlabel='Mean total time (s)',ylabel='Macro R²'); save(fig,'accuracy_cost')
        for d,g in task.groupby('dataset'):
            mat=g.pivot(index='target',columns='model',values='r2').reindex(columns=a.models); fig,ax=plt.subplots(figsize=(8,max(3,.55*len(mat)))); im=ax.imshow(mat,aspect='auto'); ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=30); ax.set_yticks(range(len(mat)),mat.index)
            for i in range(len(mat)):
                for j in range(len(mat.columns)): ax.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
            fig.colorbar(im,ax=ax,label='Mean R²'); save(fig,'heatmap_'+d)
        for (d,t),g in df.groupby(TASK):
            name=re.sub(r'[^\w.-]','_',d+'_'+t); fig,ax=plt.subplots(figsize=(6,5),subplot_kw={'projection':'polar'}); ax.set_thetamin(0); ax.set_thetamax(180); ax.plot(0,1,'k*',label='Observed')
            for m,h in g.groupby('model'): ax.scatter(np.arccos(np.clip(h.pearson_r,-1,1)),h.std_ratio,label=m,s=14,alpha=.6)
            ax.set_title('Normalized Taylor coordinates: '+d+'/'+t); ax.legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1)); save(fig,'taylor_'+name)
            points=[x for x in preds if x[:2]==(d,t) and ((df.dataset==d)&(df.target==t)&(df.run==0)&(df.model==x[2])).any()]
            if points:
                fig,ax=plt.subplots(figsize=(6,5)); lo=min(min(x[3].min(),x[4].min()) for x in points); hi=max(max(x[3].max(),x[4].max()) for x in points)
                for _,_,m,y,pred in points: ax.scatter(y,pred,s=12,alpha=.45,label=m)
                ax.plot([lo,hi],[lo,hi],'k--'); ax.set(xlabel='Observed',ylabel='Predicted',title='Common split 0: '+d+'/'+t); ax.legend(fontsize=7); save(fig,'observed_'+name)
        if not cp.empty:
            for b,g in cp.groupby('baseline'):
                fig,ax=plt.subplots(figsize=(7,max(4,.3*len(g)))); y=np.arange(len(g)); ax.plot(g.mean_delta_r2,y,'o'); valid=g.corrected_ci_low.notna(); ax.hlines(y[valid],g.loc[valid,'corrected_ci_low'],g.loc[valid,'corrected_ci_high']); ax.axvline(0); ax.set_yticks(y,g.dataset+'/'+g.target); ax.set_xlabel('ΔR²: '+a.foundation+' − '+b); save(fig,'forest_'+b)
        if params:
            pp=pd.DataFrame(params)
            for (m,param),g in pp.groupby(['model','parameter']):
                fig,ax=plt.subplots(figsize=(6,4)); v=pd.to_numeric(g.value,errors='coerce');
                if v.notna().all() and v.nunique()>7: ax.hist(v,bins=15)
                else: g.value.astype(str).value_counts().plot.bar(ax=ax)
                ax.set_title(m+' / '+param); save(fig,'hpo_'+re.sub(r'[^\w.-]','_',m+'_'+param))
        (out/'figures'/'include_figures.tex').write_text('\n'.join('\\includegraphics[width=0.9\\linewidth]{figures/'+f.name+'}' for f in sorted((out/'figures').glob('*.pdf'))))
    print(f'Valid JSON: {len(rows)} | paired records: {len(df)} | outputs: {out}')
    print(macro.to_string(index=False))
if __name__=='__main__': main()
