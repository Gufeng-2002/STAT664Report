"""Check the archived results against all three manuscript tables (no simulation)."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
A = ROOT/'experiments'/'01_affine_null'
E = ROOT/'experiments'/'02_expanded_null'
MAN = ROOT/'manuscript'
keys = ['scenario','n','predictor','hetero']

with np.load(A/'data'/'datasets.npz') as datasets, np.load(A/'data'/'calibration.npz') as cal:
    assert len(datasets.files)==24 and len(cal.files)==8
    for p in (0,1):
        for n in (30,60):
            for h in (0,1):
                key=f'p{p}_n{n}_h{h}'
                assert cal[key].shape==(2000,3) and np.isfinite(cal[key]).all()
                for s in range(3):
                    v=datasets[f'{key}_s{s}']
                    assert v.shape==(1000,n,2) and np.isfinite(v).all()
                    assert ((v[:,:,0]>0)&(v[:,:,0]<1)).all()

records=pd.read_csv(A/'results'/'decisions.csv',float_precision='round_trip')
assert len(records)==96000 and not records.duplicated(keys+['replicate','method']).any()
assert records.reject.isin([0,1]).all()
# Reconstruct the saved decisions from the stored statistics and cutoffs.
for method in ('ART-residual','MK-KKT','ART-centered'):
    r=records[records.method==method]
    assert np.array_equal(r.reject.to_numpy(),(r.statistic>r.cutoff+(1e-12 if method=='ART-centered' else 0)).astype(int))
rates=records.groupby(keys+['method']).reject.agg(['mean','count']).reset_index()
assert (rates['count']==1000).all()
rates['rate_percent']=rates['mean']*100
r=pd.read_csv(A/'results'/'official_mk_rates.csv')
assert len(r)==24 and (r.failed==0).all() and (r.valid==1000).all()
assert np.allclose(r.rate_percent,100*r.rejected/r.B)

def make_table(methods):
    out=pd.MultiIndex.from_product([range(3),[30,60]],names=['scenario','n']).to_frame(index=False)
    for p in (0,1):
        for h in (0,1):
            for method in methods:
                q=r if method=='MK-WB-R' else rates[rates.method==method]
                q=q[(q.predictor==p)&(q.hetero==h)].set_index(['scenario','n']).rate_percent
                out[f'p{p}_h{h}_{method}']=[round(q.loc[(s,n)],1) for s,n in out[['scenario','n']].itertuples(index=False,name=None)]
    return out

main=make_table(['ART-residual','MK-KKT'])
app=make_table(['ART-centered','MK-WB-R'])
for table,filename in [(main,'table1_affine_null.csv'),(app,'table3_alternative_methods.csv')]:
    archived=pd.read_csv(A/'results'/filename)
    pd.testing.assert_frame_equal(table,archived,check_dtype=False)

stats=pd.read_csv(E/'results'/'statistics.csv',float_precision='round_trip')
cal=stats[stats.phase=='calibration']; ev=stats[stats.phase=='evaluation'].copy()
assert len(cal)==3000 and len(ev)==4000
crit=cal.groupby(['n','h','scenario']).statistic.apply(lambda v:np.sort(v)[int(np.ceil(251*.95))-1]).rename('critical').reset_index()
assert np.allclose(crit.critical,pd.read_csv(E/'results'/'calibration.csv').critical)
ev=ev.merge(crit.groupby(['n','h']).critical.max().rename('cutoff').reset_index(),on=['n','h'])
ev['reject']=ev.statistic>ev.cutoff
saved=pd.read_csv(E/'results'/'decisions.csv')
assert np.array_equal(ev.reject.to_numpy(),saved.reject.to_numpy())
sec3=pd.read_csv(E/'results'/'table2_expanded_null.csv')
wide=ev.groupby(['scenario','n','h']).reject.mean().unstack().reindex(pd.MultiIndex.from_frame(sec3[['scenario','n']]))*100
assert np.allclose(wide.to_numpy(),sec3[['Homoskedastic','Heteroskedastic']].to_numpy())

tex=(MAN/'main_revised.tex').read_text()
# Only numerical body cells, ignoring n, headers and labels.
for label,table in [('tab:structural-results',main),('tab:expanded-null-results',sec3),('tab:alternative-scores',app)]:
    block=tex.split(r'\label{'+label+'}',1)[1].split(r'\end{tabular}',1)[0]
    vals=[]
    for line in block.splitlines():
        cells=line.strip().rstrip('\\').split('&')
        if len(cells)==table.shape[1] and cells[1].strip().isdigit():
            vals.append([float(x.strip()) for x in cells[2:]])
    assert np.allclose(np.asarray(vals),table.iloc[:,2:].to_numpy()), label
    print(f'{label}: all {table.iloc[:,2:].size} percentages match')
for path in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',tex):
    assert (MAN/path).is_file(),path
assert (MAN/'references.bib').is_file()
print('Archive, calibration, 108 manuscript percentages and figure-path checks passed.')
print('Official R percentages are checked against the transcribed aggregate records; individual R outcomes are unavailable.')
