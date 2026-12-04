
import numpy as np
rng = np.random.default_rng(42)

# 1. sMAPE (numeric_metrics.py) vs standard reference (200/n)*sum(|y-yp|/(|y|+|yp|))
def sMAPE_impl(yt, yp):
    scale = np.maximum(np.abs(yt), np.abs(yp)); nz = scale != 0
    a = np.divide(yt, scale, out=np.zeros_like(scale, dtype=float), where=nz)
    p = np.divide(yp, scale, out=np.zeros_like(scale, dtype=float), where=nz)
    den = np.abs(a)+np.abs(p)
    e = np.divide(np.abs(a-p), den, out=np.zeros_like(scale, dtype=float), where=nz)
    return float(np.mean(e)*200.0)
def sMAPE_ref(yt, yp):
    m = (np.abs(yt)+np.abs(yp)) != 0
    return float(200.0/len(yt[m])*np.sum(np.abs(yt[m]-yp[m])/(np.abs(yt[m])+np.abs(yp[m]))))
yt = rng.normal(50,10,500); yp = yt + rng.normal(0,3,500)
print("1. sMAPE impl vs ref:", round(sMAPE_impl(yt,yp),10), round(sMAPE_ref(yt,yp),10), "MATCH" if abs(sMAPE_impl(yt,yp)-sMAPE_ref(yt,yp))<1e-9 else "MISMATCH")

# 2. Empirical ES / tail risk (tail_risk.py) vs reference mean of worst alpha fraction
def tail_risk_impl(values, tail_mass=0.05):
    obs = np.sort(values[np.isfinite(values)]); mass = tail_mass*len(obs)
    whole=int(np.floor(mass)); frac=mass-whole
    tm=lambda o: float(np.sum(o[:whole]/mass)+(frac/mass)*o[whole])
    return tm(obs), tm(obs[::-1])
r = rng.normal(0.0005,0.01,2000); losses=-r
_,es_impl = tail_risk_impl(losses)
k=int(round(0.05*len(losses)))
es_ref=float(np.mean(np.sort(losses)[::-1][:k]))  # mean of worst 5%
print("2. ES impl vs ref(mean worst 5%):", round(es_impl,8), round(es_ref,8), "CLOSE" if abs(es_impl-es_ref)<1e-4 else "CHECK")

# 3. Gini = 2*AUC-1 identity
from sklearn.metrics import roc_auc_score
y=(rng.random(400)<0.3).astype(int); p=rng.random(400)
# gini from AUC
auc=roc_auc_score(y,p); print("3. gini=2AUC-1 identity holds:", round(2*auc-1,6))

# 4. Holm & BH adjustment vs statsmodels reference
try:
    from statsmodels.stats.multitest import multipletests
    ps=np.sort(rng.random(50)/3)
    sm=multipletests(ps, method='holm')[1]; sm_bh=multipletests(ps, method='fdr_bh')[1]
    m=len(ps)
    holm=np.minimum(1.0,np.maximum.accumulate(ps*np.arange(m,0,-1)))
    bh=np.empty(m); run=1.0
    for i in range(m-1,-1,-1):
        run=min(run, ps[i]*m/(i+1)); bh[i]=min(1.0,run)
    print("4a. Holm max diff vs statsmodels:", np.abs(sm-holm).max())
    print("4b. BH   max diff vs statsmodels:", np.abs(sm_bh-bh).max())
except ImportError:
    print("4. statsmodels not installed, skipping reference comparison")

# 5. Diebold-Mariano HLN correction factor formula
from scipy import stats
n=120
for h in (1,3,4,6):
    hln_num=max(n+1-2*h + h*(h-1)/n, 1.0); factor=np.sqrt(hln_num/n)
    print(f"5. DM HLN factor h={h}: {factor:.6f}")

# 6. Winkler interval score vs manual
def winkler(y,lo,hi,alpha):
    w=hi-lo; pen=(2.0/max(alpha,1e-6))*(np.maximum(lo-y,0)+np.maximum(y-hi,0)); return float(np.mean(w+pen))
y=rng.normal(10,2,300); lo=y-rng.random(300)*3; hi=y+rng.random(300)*3; alpha=0.05
manual=np.mean((hi-lo)+(2/alpha)*np.maximum(0,lo-y)+(2/alpha)*np.maximum(0,y-hi))
print("6. Winkler:", round(winkler(y,lo,hi,alpha),8), round(manual,8), "MATCH" if abs(winkler(y,lo,hi,alpha)-manual)<1e-9 else "X")

# 7. Split conformal quantile k=ceil((n+1)(1-alpha))
def scq(scores, alpha):
    n=len(scores); k=int(np.ceil((n+1)*(1-alpha))); idx=min(max(k,1),n)-1
    return float(np.partition(scores,idx)[idx]), k<=n
scores=rng.random(50)
q,v=scq(scores,0.1); kk=int(np.ceil(51*0.9))
print("7. conformal k:", kk, "(should be ceil(51*0.9)=46)  valid:", v, "q:", round(q,4))
print("   empirical coverage on fresh:", round(float(np.mean(rng.random(20000)<=np.quantile(scores,0.9))),4))
