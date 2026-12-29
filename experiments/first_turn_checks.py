"""Follow-up checks on experiments/first_turn_test.py (run that first; nothing is trained here).

Raw correlation with the 32-game win difference by number of first turns, the effect of
balls already down after the break, and whether the first turn adds to the saved GBM.

Usage: uv run python experiments/first_turn_checks.py
"""
import glob, pickle
import numpy as np,pandas as pd
from first_turn_test import load_wins
from signal_test import load
from train_gbm import predict_avg
d=pd.read_parquet('data/first_turn_semipro.parquet'); seeds=np.sort(d.seed.unique())
w=load_wins().set_index('seed').loc[seeds]; y=w.label.to_numpy()
P=d.pivot_table(index='seed',columns=['group','game'],values='balls1').loc[seeds]
D=P['solids'].to_numpy()-P['stripes'].to_numpy(); x=D.mean(1)
b=pd.read_parquet('data/breaks_100k').set_index('seed').loc[seeds]
nl=sum((b[f'b{i}_status']==0).astype(int) for i in range(1,8))-sum((b[f'b{i}_status']==0).astype(int) for i in range(9,16)); nl=nl.to_numpy()
m=sorted(glob.glob('models/gbm_*.pkl'))[-1]; s=pickle.load(open(m,'rb'))
f=load(0); f=f[f.seed.isin(seeds)].set_index('seed').loc[seeds].reset_index()
g=predict_avg(s['model'],f,s['features'])
c=lambda a,b:np.corrcoef(a,b)[0,1]
print(m)
for k in (1,2,4,8): print('raw corr with 32-game win,',k,'games',round(np.mean([c(D[:,i:i+k].mean(1),y) for i in range(0,8,k)]),3))
def r2(cols,i):
    A=np.c_[np.ones(len(i)),np.array(cols).T[i]]; q=np.linalg.lstsq(A,y[i],rcond=None)[0]; return c(A@q,y[i])
al=np.arange(300); rng=np.random.default_rng(0); B=[rng.integers(0,300,300) for _ in range(3000)]
def ci(fn): v=[fn(i) for i in B]; return f'{fn(al):+.3f} [{np.quantile(v,.025):+.3f},{np.quantile(v,.975):+.3f}]'
print('gbm',ci(lambda i:c(g[i],y[i])),' gbm agree',np.mean((g*y>0)[y!=0]))
print('ballsleft diff vs win',ci(lambda i:c(nl[i],y[i])),' vs balls1',ci(lambda i:c(nl[i],x[i])))
print('left after turn',ci(lambda i:c((x-nl)[i],y[i])))
print('x vs gbm',ci(lambda i:c(g[i],x[i])))
def coef(i,cols,j):
    Z=np.array([(k-k.mean())/k.std() for k in cols]).T[i]; A=np.c_[np.ones(len(i)),Z]; return np.linalg.lstsq(A,y[i],rcond=None)[0][j+1]
print('win ~ ft + left: ft',ci(lambda i:coef(i,[x,nl],0)),'left',ci(lambda i:coef(i,[x,nl],1)))
print('win ~ gbm + ft: gbm',ci(lambda i:coef(i,[g,x],0)),'ft',ci(lambda i:coef(i,[g,x],1)))
print('in-sample corr gbm+ft',r2([g,x],al)); print('bih boards',b.bcue_status.ne(0).mean())
bi=b.bcue_status.ne(0).to_numpy(); print('corr no-bih',c(x[~bi],y[~bi]),'bih',c(x[bi],y[bi]),bi.sum())
print('ceiling raw for clean label', np.sqrt(max(0,1-np.mean(sum((w[f"wins_{q}"]/32)*(1-w[f"wins_{q}"]/32) for q in ("solids","stripes")))/31/y.var(ddof=1))))
