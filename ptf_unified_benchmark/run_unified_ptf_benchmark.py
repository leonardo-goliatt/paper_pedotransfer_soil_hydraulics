#!/usr/bin/env python3
"""Unified single-output PTF benchmark.

Primary comparison:
ElasticNet, KNN, SVR, XGBoost, MLP: Bayesian HPO inside each outer-training set.
TabICL: pretrained/fixed, no dataset-specific HPO.
All models share the exact same outer split for a dataset/target/run.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from data_loader import load_all

def jdefault(x):
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.floating,)): return float(x)
    if isinstance(x,np.ndarray): return x.tolist()
    raise TypeError(type(x).__name__)

def split_hash(train_idx,test_idx):
    h=hashlib.sha256()
    h.update(np.asarray(train_idx,dtype=np.int64).tobytes())
    h.update(b"|")
    h.update(np.asarray(test_idx,dtype=np.int64).tobytes())
    return h.hexdigest()

def exact_x_groups(X):
    return pd.util.hash_pandas_object(pd.DataFrame(X),index=False).to_numpy()

def outer_split(X, seed, test_size=.30, group_repeated_x=True):
    idx=np.arange(len(X))
    groups=exact_x_groups(X)
    if group_repeated_x and pd.Series(groups).nunique() < len(X):
        gss=GroupShuffleSplit(n_splits=1,test_size=test_size,random_state=seed)
        tr,te=next(gss.split(X,groups=groups))
    else:
        tr,te=train_test_split(idx,test_size=test_size,random_state=seed)
    return np.sort(tr),np.sort(te)

def metrics(y,p):
    return {
        "r2":float(r2_score(y,p)),
        "rmse":float(mean_squared_error(y,p)**0.5),
        "mae":float(mean_absolute_error(y,p)),
        "bias":float(np.mean(np.asarray(p)-np.asarray(y))),
        "pearson_r":float(np.corrcoef(y,p)[0,1]) if len(y)>1 and np.std(y)>0 and np.std(p)>0 else None,
    }

def suggest(trial, model):
    if model=="elasticnet":
        return dict(alpha=trial.suggest_float("alpha",1e-6,10,log=True),
                    l1_ratio=trial.suggest_float("l1_ratio",0,1))
    if model=="knn":
        return dict(n_neighbors=trial.suggest_int("n_neighbors",2,40),
                    weights=trial.suggest_categorical("weights",["uniform","distance"]),
                    p=trial.suggest_int("p",1,2))
    if model=="svr":
        return dict(C=trial.suggest_float("C",1e-3,1e3,log=True),
                    epsilon=trial.suggest_float("epsilon",1e-4,1,log=True),
                    gamma=trial.suggest_float("gamma",1e-5,10,log=True),
                    kernel="rbf")
    if model=="xgb":
        return dict(n_estimators=trial.suggest_int("n_estimators",100,1200),
                    max_depth=trial.suggest_int("max_depth",2,10),
                    learning_rate=trial.suggest_float("learning_rate",1e-3,.3,log=True),
                    subsample=trial.suggest_float("subsample",.5,1),
                    colsample_bytree=trial.suggest_float("colsample_bytree",.5,1),
                    min_child_weight=trial.suggest_float("min_child_weight",1e-2,20,log=True),
                    reg_alpha=trial.suggest_float("reg_alpha",1e-8,10,log=True),
                    reg_lambda=trial.suggest_float("reg_lambda",1e-8,100,log=True))
    if model=="mlp":
        return dict(n_layers=trial.suggest_int("n_layers",1,3),
                    units=trial.suggest_categorical("units",[32,64,128,256]),
                    dropout=trial.suggest_float("dropout",0,.4),
                    learning_rate=trial.suggest_float("learning_rate",1e-5,1e-2,log=True),
                    l2=trial.suggest_float("l2",1e-8,1e-2,log=True),
                    batch_size=trial.suggest_categorical("batch_size",[16,32,64]))
    raise KeyError(model)

def make_sklearn(model, params, seed):
    if model=="elasticnet":
        reg=ElasticNet(max_iter=20000,random_state=seed,**params)
        return Pipeline([("scale",StandardScaler()),("reg",reg)])
    if model=="knn":
        reg=KNeighborsRegressor(**params)
        return Pipeline([("scale",StandardScaler()),("reg",reg)])
    if model=="svr":
        reg=SVR(**params)
        return Pipeline([("scale",StandardScaler()),("reg",reg)])
    if model=="xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(objective="reg:squarederror",random_state=seed,n_jobs=1,tree_method="hist",**params)
    raise KeyError(model)

def fit_predict_mlp(Xtr,ytr,Xte,params,seed,opts):
    import torch
    from torch import nn
    import copy
    torch.manual_seed(seed)
    device=torch.device(opts.device)
    tr,va=outer_split(Xtr,seed,test_size=.2)
    sx=StandardScaler().fit(Xtr[tr]) if opts.scale_x else None
    sy=StandardScaler().fit(ytr[tr,None]) if opts.scale_y else None
    def tx(x): return torch.as_tensor(sx.transform(x) if sx else x,dtype=torch.float32,device=device)
    def ty(y): return torch.as_tensor(sy.transform(y[:,None]) if sy else y[:,None],dtype=torch.float32,device=device)
    A,B,V,W=tx(Xtr[tr]),ty(ytr[tr]),tx(Xtr[va]),ty(ytr[va])
    layers=[]; width=A.shape[1]
    for _ in range(params['n_layers']):
        layers.extend([nn.Linear(width,params['units']),nn.ReLU(),nn.Dropout(params['dropout'])]); width=params['units']
    layers.append(nn.Linear(width,1))
    net=nn.Sequential(*layers).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=params['learning_rate'],weight_decay=params['l2'])
    loss=nn.MSELoss(); best=float('inf'); state=None; stale=0
    start=time.perf_counter()
    for epoch in range(opts.mlp_epochs):
        net.train()
        for ix in torch.randperm(len(A),device=device).split(params['batch_size']):
            opt.zero_grad(); l=loss(net(A[ix]),B[ix]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v=loss(net(V),W).item()
        if v<best:
            best=v; state=copy.deepcopy(net.state_dict()); stale=0
        else: stale+=1
        if stale>=40: break
    if state is None: raise ValueError('MLP validation loss not finite')
    net.load_state_dict(state); net.eval()
    fit=time.perf_counter()-start; start=time.perf_counter()
    with torch.no_grad(): pred=net(tx(Xte)).cpu().numpy()
    if sy: pred=sy.inverse_transform(pred)
    return pred.ravel(),fit,time.perf_counter()-start

def cv_score(X,y,model,params,seed,folds,opts):
    groups=exact_x_groups(X)
    splits=list(GroupKFold(n_splits=folds).split(X,y,groups)) if len(np.unique(groups))<len(X) else list(KFold(n_splits=folds,shuffle=True,random_state=seed).split(X))
    vals=[]
    for tr,va in splits:
        if model=='knn' and params['n_neighbors']>len(tr): raise ValueError('KNN exceeds fold size')
        p,_,_=fit_final(X[tr],y[tr],X[va],model,params,seed,opts)
        vals.append(r2_score(y[va],p))
    score=float(np.mean(vals))
    if not np.isfinite(score): raise ValueError('Nonfinite CV score')
    return score

def tune(X,y,model,seed,trials,folds,opts):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    def obj(t):
        params=suggest(t,model)
        return cv_score(X,y,model,params,seed,folds,opts)
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed))
    t=time.perf_counter(); study.optimize(obj,n_trials=trials,catch=(ValueError,)); elapsed=time.perf_counter()-t
    return study.best_params,float(study.best_value),elapsed

def fit_final(Xtr,ytr,Xte,model,params,seed,opts):
    if model=='mlp': return fit_predict_mlp(Xtr,ytr,Xte,params,seed,opts)
    t=time.perf_counter()
    est=make_sklearn(model,params,seed)
    if model!='xgb':
        if not opts.scale_x: est.set_params(scale='passthrough')
        if opts.scale_y: est=TransformedTargetRegressor(regressor=est,transformer=StandardScaler())
    est.fit(Xtr,ytr); fit_time=time.perf_counter()-t
    t=time.perf_counter(); pred=est.predict(Xte); return pred,fit_time,time.perf_counter()-t

def fit_tabicl(Xtr,ytr,Xte,seed,device):
    from tabicl import TabICLRegressor
    kwargs={"random_state":seed}
    if device: kwargs["device"]=device
    try: est=TabICLRegressor(**kwargs)
    except TypeError:
        kwargs.pop("device",None); est=TabICLRegressor(**kwargs)
    t=time.perf_counter(); est.fit(Xtr,ytr); fit=time.perf_counter()-t
    t=time.perf_counter(); p=est.predict(Xte); infer=time.perf_counter()-t
    return np.asarray(p).ravel(),fit,infer

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--processed-dir",default="data/processed")
    ap.add_argument("--out",default="results_v4/json")
    ap.add_argument("--runs",type=int,default=20)
    ap.add_argument("--trials",type=int,default=30)
    ap.add_argument("--inner-folds",type=int,default=5)
    ap.add_argument("--models",nargs="+",default=["elasticnet","knn","svr","xgb","mlp","tabicl"])
    ap.add_argument("--datasets",nargs="+",default=None)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--scale-x",action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument("--scale-y",action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument("--mlp-epochs",type=int,default=300)
    ap.add_argument("--force",action="store_true")
    a=ap.parse_args()
    import importlib.metadata as md
    import importlib
    for mod in ({"torch"} if "mlp" in a.models else set()) | ({"tabicl"} if "tabicl" in a.models else set()) | ({"xgboost"} if "xgb" in a.models else set()) | ({"optuna"} if set(a.models)-{"tabicl"} else set()): importlib.import_module(mod)
    if "mlp" in a.models:
        import torch
        if a.device.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; use --device cpu")
    versions={k:md.version(k) for k in ["numpy","pandas","scikit-learn","scipy","torch","optuna","xgboost","tabicl"] if any(d.metadata["Name"].lower()==k for d in md.distributions())}
    config={"scale_x":a.scale_x,"scale_y":a.scale_y,"mlp_epochs":a.mlp_epochs,"trials":a.trials,"inner_folds":a.inner_folds,"device":a.device,"versions":versions,"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    all_data=load_all(a.processed_dir)
    names=a.datasets or list(all_data)
    for dn in names:
        d=all_data[dn]; X=d["X"]
        for j,target in enumerate(d["target_names"]):
            y=d["Y"][:,j]
            for run in range(a.runs):
                seed=20261220+run
                tr,te=outer_split(X,seed,group_repeated_x=True)
                sh=split_hash(tr,te)
                for model in a.models:
                    fn=out/f"{dn}__{target.replace('/','_')}__run{run:02d}__{model}.json"
                    if fn.exists() and not a.force:
                        try:
                            old=json.loads(fn.read_text())
                            if old.get("config")==config and old.get("dataset_sha256")==d["file_sha256"] and old.get("split",{}).get("hash")==sh: print("SKIP",fn.name); continue
                            raise RuntimeError(f"Incompatible existing result: {fn}; use a new directory or --force")
                        except (ValueError, OSError): pass
                    started=time.perf_counter()
                    hpo=None; best={}
                    if model!="tabicl":
                        best,bestcv,hpot=tune(X[tr],y[tr],model,seed,a.trials,a.inner_folds,a)
                        hpo={"method":"Optuna-TPE","n_trials":a.trials,"inner_folds":a.inner_folds,
                             "objective":"mean_inner_cv_r2","best_score":bestcv,"seconds":hpot}
                        pred,fit_t,infer_t=fit_final(X[tr],y[tr],X[te],model,best,seed,a)
                    else:
                        pred,fit_t,infer_t=fit_tabicl(X[tr],y[tr],X[te],seed,a.device)
                    rec={
                        "schema_version":"4.0","config":config,"dataset":dn,"domain":d["domain"],"target":target,
                        "dataset_file":d["path"],"dataset_sha256":d["file_sha256"],
                        "feature_names":d["feature_names"],"model":model,"run":run,"seed":seed,
                        "split":{"train_idx":tr.tolist(),"test_idx":te.tolist(),"hash":sh,
                                 "grouped_by_exact_X":True},
                        "hpo":hpo,"best_hyperparameters":best,
                        "y_true":y[te].tolist(),"y_pred":np.asarray(pred).tolist(),
                        "metrics":metrics(y[te],pred),
                        "timing":{"fit_seconds":fit_t,"inference_seconds":infer_t,
                                  "total_seconds":time.perf_counter()-started},
                    }
                    tmp=fn.with_suffix(".tmp")
                    tmp.write_text(json.dumps(rec,indent=2,default=jdefault,allow_nan=False))
                    tmp.replace(fn)
                    print("OK",fn.name,rec["metrics"]["r2"])
if __name__=="__main__": main()
