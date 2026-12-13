import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize_scalar
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
TAU=.8; ALPHA=.05; B=200; M=250
GRID=np.linspace(.1,.9,9)
SHAPES={'affine':lambda x:x,'kink':lambda x:abs(x-.5),'offcenter':lambda x:abs(x-.3),'quadratic':lambda x:(x-.5)**2,'oscillatory':lambda x:np.cos(4*np.pi*x)}
MEAN={'affine':.5,'kink':.25,'offcenter':.29,'quadratic':1/12,'oscillatory':0.}
VAR={'affine':1/12,'kink':1/48,'offcenter':((.3**3+.7**3)/3)-.29**2,'quadratic':1/180,'oscillatory':.5}
def m(x,s): return (1 if s=='affine' else .5)*(SHAPES[s](x)-MEAN[s])/np.sqrt(VAR[s])
def sigma(x,h): return np.ones_like(x) if h==0 else (2-1.5*x)/np.sqrt(1.75)
SHIFT=t.ppf(TAU,4)
def generate(rng,n,h,s):
    x=np.sort(rng.random(n)); e=(rng.standard_t(4,n)-SHIFT)/np.sqrt(2)
    return x,m(x,s)+sigma(x,h)*e

def fit(x,y):
    # Quantile-regression dual: max y^T w, V^T w=0, tau-1<=w<=tau.
    best=np.inf; residual=None; knot=None
    V0=np.vstack((np.ones(len(x)),x))
    for k in [None,*GRID]:
        V=V0 if k is None else np.vstack((V0,np.maximum(x-k,0)))
        if k is not None and not (x[0]<k<x[-1]): continue
        res=linprog(-y,A_eq=V,b_eq=np.zeros(V.shape[0]),bounds=(TAU-1,TAU),method='highs-ds')
        if not res.success: raise RuntimeError(res.message)
        loss=-res.fun
        if residual is None or loss<best-1e-9:
            beta=-res.eqlin.marginals; residual=y-beta@V; best=loss; knot=k
            check=np.maximum(TAU*residual,(TAU-1)*residual).sum()
            if abs(check-loss)>1e-6: raise RuntimeError((check,loss))
    return residual,knot

def windows(n):
    widths=sorted(set(max(8,round(n*f)) for f in (1/6,1/3,1/2,2/3,1)))
    return [(a,a+w) for w in widths for a in sorted(set(range(0,n-w+1,max(1,w//2)))|{n-w})]
def stat(x,y,rng,win):
    r,k=fit(x,y); r[np.abs(r)<1e-8]=0.; u=rng.random(len(x)); v=0.
    for a,b in win:
        ell=b-a; ranks=np.argsort(np.lexsort((u[a:b],r[a:b])))+1
        v=max(v,np.max(np.abs(np.cumsum(ranks-(ell+1)/2)))/ell**1.5)
    return v,k
NULLS=('affine','kink','offcenter')
def run(setting):
    n,h=setting; rng=np.random.default_rng([20261213,n,h]); win=windows(n); rows=[]
    for phase,ss,reps in [('calibration',NULLS,M),('evaluation',tuple(SHAPES),B)]:
        for s in ss:
            for b in range(reps):
                x,y=generate(rng,n,h,s); val,k=stat(x,y,rng,win)
                rows.append((n,h,phase,s,b,val,k))
    return rows

def summarize(df):
    cal=df[df.phase=='calibration']; ev=df[df.phase=='evaluation'].copy()
    cuts=cal.groupby(['n','h','scenario']).statistic.apply(lambda a:np.sort(a)[int(np.ceil((M+1)*(1-ALPHA)))-1]).rename('critical').reset_index()
    common=cuts.groupby(['n','h']).critical.max().rename('cutoff').reset_index()
    ev=ev.merge(common,on=['n','h']); ev['reject']=ev.statistic>ev.cutoff
    rates=ev.groupby(['scenario','n','h']).reject.agg(['sum','count','mean']).reset_index(); rates['rate_percent']=100*rates['mean']
    return cuts,ev,rates

def separation():
    x=(np.arange(10000)+.5)/10000; yy=[]
    def err(y,k):
        V=np.c_[np.ones(len(x)),x,np.maximum(x-k,0)]; b=np.linalg.lstsq(V,y,rcond=None)[0]; return np.mean((y-V@b)**2)
    for s in SHAPES:
        y=m(x,s); grid=np.linspace(.001,.999,101); vals=np.array([err(y,k) for k in grid]); candidates=[vals.min()]
        for i in range(1,len(grid)-1):
            if vals[i]<=vals[i-1] and vals[i]<=vals[i+1]: candidates.append(minimize_scalar(lambda k:err(y,k),bounds=(grid[i-1],grid[i+1]),method='bounded').fun)
        yy.append((s,min(err(y,k) for k in GRID),min(candidates),np.var(y)))
    return pd.DataFrame(yy,columns=['scenario','grid_distance_sq','approx_free_knot_distance_sq','signal_variance'])
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Reproduce Section 3.')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results'/'rerun_python')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args(); root=args.output; root.mkdir(parents=True,exist_ok=True)
    sep=separation(); print(sep.to_string(index=False),flush=True); sep.to_csv(root/'separation.csv',index=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for group in pool.map(run,[(n,h) for n in (60,150) for h in (0,1)]) for r in group]
    df=pd.DataFrame(rows,columns=['n','h','phase','scenario','replicate','statistic','fitted_knot']); df.to_csv(root/'statistics.csv',index=False)
    cuts,ev,rates=summarize(df); cuts.to_csv(root/'cutoffs.csv',index=False); ev.to_csv(root/'decisions.csv',index=False); rates.to_csv(root/'rates.csv',index=False)
    print(rates.pivot(index=['scenario','n'],columns='h',values='rate_percent').to_string(),flush=True)

    main=rates[rates.scenario.isin(['kink','quadratic','oscillatory'])].pivot(index=['scenario','n'],columns='h',values='rate_percent').reindex(pd.MultiIndex.from_product([['kink','quadratic','oscillatory'],[60,150]],names=['scenario','n']))
    main.columns=['Homoskedastic','Heteroskedastic']; main.round(1).to_csv(root/'main_table.csv')
