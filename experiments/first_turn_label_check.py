"""Does the first-turn label hold up on the 10,000 training boards? (It mostly does not:
see docs/DECISIONS.md.) Compares it with the win labels, nothing is trained.

Usage: uv run python experiments/first_turn_label_check.py
"""
import pandas as pd,numpy as np,glob
rd=lambda p:pd.concat(map(pd.read_parquet,sorted(glob.glob(p+'/*.parquet')))).query("error=='' or error!=error").set_index('seed')
fast=rd('data/labels_semipro_fast').label; cl=rd('data/labels_semipro_clean32'); tr=rd('data/labels_semipro_train32')
def lab(d,col,gm=None):
    if gm: d=d[d.game.isin(gm)]
    p=d.groupby(['seed','group'])[col].mean().unstack(); return p.solids-p.stripes
a=pd.read_parquet('data/first_turn_semipro.parquet'); n=pd.read_parquet('data/labels_first_turn_semipro')
rng=np.random.default_rng(0)
def c(x,y,t):
    i=x.index.intersection(y.index); x,y=x[i].to_numpy(),y[i].to_numpy()
    b=[np.corrcoef(x[k],y[k])[0,1] for k in (rng.integers(0,len(i),len(i)) for _ in range(1000))]
    print(f'{t:42s} n={len(i):5d} {np.corrcoef(x,y)[0,1]:+.3f} [{np.quantile(b,.025):+.3f},{np.quantile(b,.975):+.3f}]')
x8=lab(a,'balls1'); x4=lab(a,'balls1',range(50,54)); xn=lab(n,'balls')
c(x8,cl.label,'test300 ft8 vs clean32'); c(x4,cl.label,'test300 ft4 vs clean32'); c(x4,fast,'test300 ft4 vs fast4')
c(xn,fast,'10k ft4 vs fast4'); c(xn,tr.label,'10k ft4 vs train32')
c(cl.label,fast,'clean32 vs fast4 (shared games)'); c(tr.label,fast,'train32 vs fast4')
print('sd',cl.label.std(),tr.label.std(),fast.std())
br=pd.read_parquet('data/breaks_100k').set_index('seed')
nl=sum((br[f'b{i}_status']==0).astype(int) for i in range(1,8))-sum((br[f'b{i}_status']==0).astype(int) for i in range(9,16))
for nm,l in (('clean32',cl.label),('train32',tr.label),('fast4',fast)): c(nl,l,'balls-left diff vs '+nm)
r=n.drop_duplicates('seed').set_index('seed').bih
c(xn[~r],fast,'10k no scratch vs fast4'); c(xn[r],fast,'10k scratch vs fast4')
# corrected size: divide out the noise. Real share of a 4-game win label, from the 32-game sets
def noise32(d): return sum((d[f'wins_{g}']/32)*(1-d[f'wins_{g}']/32) for g in ('solids','stripes')).mean()/31
real=np.mean([d.label.var()-noise32(d) for d in (cl,tr)]); relw=real/fast.var()
half=np.corrcoef(lab(n,'balls',(50,51)),lab(n,'balls',(52,53)))[0,1]; relf=2*half/(1+half)
i=xn.index; y=fast[i].to_numpy(); x=xn.to_numpy(); m=nl[i].to_numpy(); left=x-m
print(f'4-game win label vs true difference {relw**.5:.2f} | first-turn reliability {relf:.2f}')
def fit(k):
    A=np.c_[np.ones(len(k)),(x[k]-x.mean())/x.std(),(m[k]-m.mean())/m.std()]; return np.linalg.lstsq(A,y[k],rcond=None)[0][1:]
B=[rng.integers(0,len(i),len(i)) for _ in range(1000)]
for t,v,rel in (('balls made',x,relf),('balls left after',left,None),('balls left before',-m,None)):
    b=[np.corrcoef(v[k],y[k])[0,1] for k in B]; q=np.array([np.corrcoef(v,y)[0,1],*np.quantile(b,[.025,.975])])/relw**.5
    print(f'{t:18s} est. corr with true win difference {q.round(2)}'+(f'  noise-free {(q/rel**.5).round(2)}' if rel else ''))
f=np.array([fit(k) for k in B]); print('win ~ made + left before:',fit(np.arange(len(i))).round(4),np.quantile(f,[.025,.975],axis=0).round(4).tolist())
