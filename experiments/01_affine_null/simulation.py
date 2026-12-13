"""Archived Section 2 implementation, with portable output paths.
MK-wild in this script is the historical Python port, not official R MK-WB.
The manuscript uses the separately supplied official R rates. The original
random streams, fit, score functions, and calibration are unchanged.
"""
import numpy as np, pandas as pd
from scipy.stats import t, norm
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.sparse import eye,hstack,csr_matrix
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
B=1000; M=2000; NB=200; tau=.8; alpha=.05
from scipy.stats import truncnorm
L=truncnorm(-2,2,loc=.5,scale=.25); Z=1

def g(s,x): return [lambda x:x,lambda x:abs(x-.5),lambda x:(x-.5)**2][s](x)
def expectation(f,p): return quad(lambda x:f(x)*(1 if p==0 else L.pdf(x)),0,1,points=[.5],epsabs=1e-11)[0]
mu=np.array([[expectation(lambda x:g(s,x),p) for s in range(3)] for p in range(2)])
var=np.array([[expectation(lambda x:(g(s,x)-mu[p,s])**2,p) for s in range(3)] for p in range(2)])
noise=np.array([expectation(lambda x:(2-1.5*x)**2,p) for p in range(2)])
def sigma(x,h,p): return np.ones_like(x) if h==0 else (2-1.5*x)/np.sqrt(noise[p])
def m(x,s,p,h): return (1 if s==0 else .5)*(g(s,x)-mu[p,s])/np.sqrt(var[p,s])
def run(args):
    p,n,h=args
    rng=np.random.default_rng(np.random.SeedSequence([6642027,p,n,h]))
    widths=sorted(set(max(8,round(n*f)) for f in (1/6,1/3,1/2,2/3,1)))
    windows=[(a,a+w) for w in widths for a in sorted(set(range(0,n-w+1,max(1,w//2)))|{n-w})]
    I=eye(n,format='csr'); c=np.r_[0.,0.,np.full(n,tau),np.full(n,1-tau)]
    shift=t.ppf(tau,4)
    bootrng=np.random.default_rng([6642027,91,p,n,h])
    def generate(s):
        x=rng.random(n); x=L.ppf(x*Z) if p else x
        e=(rng.standard_t(4,n)-shift)/np.sqrt(2)
        return np.c_[x,m(x,s,p,h)+sigma(x,h,p)*e]
    def stat(d, bootstrap=False):
        x,y=d[np.argsort(d[:,0])].T; V=np.c_[np.ones(n),x]
        # Exact affine quantile fit: optimum at a line through two observations (a.s.).
        i,j=np.triu_indices(n,1); slopes=(y[j]-y[i])/(x[j]-x[i]); intercept=y[i]-slopes*x[i]
        residual=y[None,:]-intercept[:,None]-slopes[:,None]*x[None,:]
        losses=np.sum(np.maximum(tau*residual,(tau-1)*residual),axis=1)
        r=residual[np.argmin(losses)].copy(); r[np.abs(r)<1e-8]=0
        v=rng.random(n); a=0.
        for l,h2 in windows:
            w=h2-l; ranks=np.argsort(np.lexsort((v[l:h2],r[l:h2])))+1
            a=max(a,np.max(np.abs(np.cumsum(ranks-(w+1)/2)))/w**1.5)
        k=np.r_[.05,x[(x>.05)&(x<.95)],.95]; W=np.minimum(x[:,None]-k,0)
        psi=tau-(r<0).astype(float); zeros=np.flatnonzero(r==0)
        V=V.T; psi[zeros]=0
        psi[zeros]=np.linalg.lstsq(V[:,zeros],-V@psi,rcond=None)[0]
        assert np.max(np.abs(V@psi))<1e-6 and np.all(psi[zeros]>=tau-1-1e-6) and np.all(psi[zeros]<=tau+1e-6)
        b=np.max(np.abs(psi@W))/np.sqrt(n)
        # Integer centering at tau=4/5 prevents artificial floating-point tie breaks.
        assert tau==.8
        z=5*(r<=0).astype(int)-4
        c=max(np.max(np.abs(np.cumsum(z[l:k])))/(2*np.sqrt(k-l)) for l,k in windows)
        if bootstrap:
            v,pv,cross=mk_wild(x,r,residual,bootrng)
            return a,b,c,v,pv,cross
        return a,b,c
    null=np.array([stat(generate(0)) for _ in range(M)])
    cut=np.sort(null,axis=0)[int(np.ceil((M+1)*(1-alpha)))-1]
    C=np.array([[generate(s) for _ in range(B)] for s in range(3)])
    obs=np.array([[stat(d,True) for d in C[s]] for s in range(3)])
    counts=np.concatenate([obs[:,:,:2]>cut[:2],obs[:,:,2:3]>cut[2]+1e-12,obs[:,:,4:5]<alpha],axis=2).sum(axis=1)
    print(args, counts.tolist(), "failed",np.isnan(obs[:,:,4]).sum(),flush=True)
    return args,C,obs,null,cut


# Independent Python implementation of cross-sectional KinkTest, MultiKink
# 0.2.0, default nid / Hall-Sheather, NB=200. Source:
# https://raw.githubusercontent.com/cran/MultiKink/master/R/mkqr.R
# The package uses strict <, whereas the paper writes <=.
def mk_wild(x,r,candidates,rng):
    n=len(x); V=np.c_[np.ones(n),x]
    k=np.linspace(*np.quantile(x,[.1,.9]),100); W=np.minimum(x[:,None]-k,0)
    Tobs=np.max(np.abs((tau-(r<0))@W))/np.sqrt(n)
    z=norm.ppf(tau); bw=n**(-1/3)*norm.ppf(.975)**(2/3)*((1.5*norm.pdf(z)**2)/(2*z*z+1))**(1/3)
    def qr(q):
        loss=np.sum(np.maximum(q*candidates,(q-1)*candidates),axis=1)
        return candidates[np.argmin(loss)]
    gap=qr(tau-bw)-qr(tau+bw)
    eps=np.finfo(float).eps**(2/3)
    with np.errstate(divide='ignore',invalid='ignore'):
        density=np.maximum(0,2*bw/(gap-eps))
    weighted=V.T*density; A=weighted@V; RHS=weighted@W
    if not np.isfinite(A).all() or np.linalg.matrix_rank(A)<2:
        return Tobs,np.nan,int(np.sum(gap<=0))
    W0=W-V@np.linalg.solve(A,RHS)
    # Distribution-equivalent Bernoulli scores times Rademacher multipliers.
    psi=tau-(rng.random((NB,n))<tau)
    mult=2*rng.integers(0,2,size=(NB,n))-1
    boot=np.max(np.abs((psi*mult)@W0),axis=1)/np.sqrt(n)
    return Tobs,np.mean(boot>Tobs),int(np.sum(gap<=0))

METHODS=['ART-residual','MK-KKT','ART-centered','MK-wild']
SETTINGS=[(p,n,h) for p in range(2) for n in (30,60) for h in range(2)]
def collect(results,out):
    out=Path(out); out.mkdir(exist_ok=True,parents=True)
    rows=[]; arrays={}; cal={}
    for (p,n,h),C,obs,null,cut in results:
        key=f'p{p}_n{n}_h{h}'; cal[key]=null
        for s in range(3):
            arrays[f'{key}_s{s}']=C[s]
            for b in range(B):
                for j,method in enumerate(METHODS):
                    pv=obs[s,b,4] if j==3 else np.nan
                    decision=(float(pv<alpha) if np.isfinite(pv) else np.nan) if j==3 else float(obs[s,b,j]>cut[j]+(1e-12 if j==2 else 0))
                    rows.append((p,n,h,s,b,method,obs[s,b,j],cut[j] if j<3 else np.nan,pv,decision,obs[s,b,5] if j==3 else np.nan))
    df=pd.DataFrame(rows,columns=['predictor','n','hetero','scenario','replicate','method','statistic','cutoff','pvalue','reject','nonpositive_density_gap_count'])
    assert len(df)==24*B*4
    df.to_csv(out/'decisions.csv',index=False)
    np.savez_compressed(out/'datasets.npz',**arrays); np.savez_compressed(out/'calibration.npz',**cal)
    return df,arrays,cal

def tables(df,out):
    out=Path(out)
    rates=df.groupby(['scenario','n','predictor','hetero','method']).reject.agg(['mean','count','size']).reset_index()
    rates['rate_percent']=rates['mean']*100
    rates.to_csv(out/'rates.csv',index=False)
    wide=rates.pivot(index=['scenario','n'],columns=['predictor','hetero','method'],values='rate_percent')
    main=wide.reindex(columns=pd.MultiIndex.from_product([[0,1],[0,1],METHODS[:2]],names=wide.columns.names))
    appendix=wide.reindex(columns=pd.MultiIndex.from_product([[0,1],[0,1],METHODS[2:]],names=wide.columns.names))
    main.to_csv(out/'main_table.csv'); appendix.to_csv(out/'appendix_table.csv')
    return main,appendix,rates



def export_r(input_npz, out):
    """Lossless NumPy C-order export for the official R script; temporary files only."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    with np.load(input_npz) as data:
        for p, n, h in SETTINGS:
            for s in range(3):
                key = f'p{p}_n{n}_h{h}_s{s}'
                arr = np.ascontiguousarray(data[key], dtype='<f8')
                assert arr.shape == (B,n,2)
                arr.tofile(out / f'{key}.bin')
                rows.append((key,p,n,h,s,B,f'{key}.bin',1000*len(rows)))
    pd.DataFrame(rows,columns=['key','predictor','n','hetero','scenario','B','file','seed_offset']).to_csv(out/'manifest.csv',index=False)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Reproduce the archived Python affine-null simulation.')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results'/'rerun_python')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--export-r',type=Path,help='Export archived datasets for R into this directory, then exit.')
    args=parser.parse_args()
    if args.export_r is not None:
        export_r(Path(__file__).parent/'data'/'datasets.npz',args.export_r)
    else:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                df,arrays,cal=collect(pool.map(run,SETTINGS),args.output)
        main,appendix,rates=tables(df,args.output)
        (args.output/'appendix_table.csv').rename(args.output/'python_port_table.csv')
        print(main.round(1)); print('Python wild-bootstrap port is NOT the official R result.')
