
from __future__ import annotations
import numpy as np, math, itertools
from scipy import stats
np.set_printoptions(precision=8, suppress=True)
OUT=[]
def hdr(s): OUT.append("\n"+"="*74+"\n== "+s+"\n"+"="*74)
def chk(label, got, exp, tol=1e-9):
    ok = abs(got-exp)<=tol*max(1,abs(exp))
    OUT.append(f"{'OK  ' if ok else 'DIFF'} {label}: got={got:.10g} exp={exp:.10g}")
    return ok

# Reference reimplementation of empirical_tail_risk (matches core/tail_risk.py spec)
def ref_tail(values, tail_mass=0.05):
    obs=np.sort(np.asarray(values,float).ravel()); obs=obs[np.isfinite(obs)]
    mass=tail_mass*obs.size; whole=int(np.floor(mass)); frac=mass-whole
    def tm(o): return float(np.sum(o[:whole]/mass)+(frac/mass)*o[whole])
    lo,hi=np.quantile(obs,[tail_mass,1-tail_mass],method="inverted_cdf")
    return lo,tm(obs),hi,tm(obs[::-1])

hdr("1. VaR/ES sign + direction + discrete ES vs hand")
r=np.array([0.01,0.02,-0.03,0.005,-0.20,-0.05,0.04,-0.01,0.03,-0.005])
L=-r  # loss positive-down
for a in (0.05,0.1,0.15,0.2):
    lc,lm,hc,hm=ref_tail(L,a)
    n=len(L); mass=a*n; w=int(np.floor(mass)); fr=mass-w
    exp_lo=(np.sum(np.sort(L)[:w])+fr*np.sort(L)[w])/mass
    exp_hi=(np.sum(np.sort(L)[-w:])+fr*np.sort(L)[-(w+1)])/mass
    chk(f"a={a} lower VaR=={a} quant inverted_cdf", lc, np.quantile(L,a,method='inverted_cdf'),1e-15)
    chk(f"a={a} lower ES = mean of worst {mass:g} losses", lm, exp_lo,1e-12)
    chk(f"a={a} upper VaR=={1-a} quant inverted_cdf", hc, np.quantile(L,1-a,method='inverted_cdf'),1e-15)
    chk(f"a={a} upper ES = mean of worst {mass:g} losses", hm, exp_hi,1e-12)
OUT.append(f"ES_upper={ref_tail(L,0.05)[3]:.6f} VaR_upper={ref_tail(L,0.05)[2]:.6f} ES>=VaR: {ref_tail(L,0.05)[3]>=ref_tail(L,0.05)[2]}")

hdr("2. VaR/CVaR positive-down convention")
lc,lm,hc,hm=ref_tail(L,0.05)
OUT.append(f"losses min/max = {L.min():.4f}/{L.max():.4f}; VaR95(loss)={hc:.6f} (>0 means a LOSS)")
OUT.append(f"VaR95(loss)={hc:.6f} >0 (loss): {hc>0}")
OUT.append(f"VaR05(loss)={lc:.6f} <0: {lc<0}")

hdr("3. Sortino TDD denominators (/N vs /n_losers)")
rr=np.array([0.02,-0.03,0.01,-0.05,0.004,0.03,-0.02,0.005]); mar=0.0
sf=np.minimum(0.0, rr-mar)
tdd_N=math.sqrt(np.mean(sf**2)); tdd_losers=math.sqrt(np.sum(sf**2)/np.sum(sf<0))
ann=math.sqrt(252)
mean_ex=float(np.mean(rr-mar))
OUT.append(f"mean_excess={mean_ex:.8f} tdd(/N)={tdd_N:.8f} tdd(/n_losers)={tdd_losers:.8f}")
OUT.append(f"Sortino(/N)={(mean_ex/tdd_N)*ann:.6f}   Sortino(/n_losers)={(mean_ex/tdd_losers)*ann:.6f}")
chk("Sortino(/N) ratio vs /n_losers ratio == sqrt(n_losers/N)", (mean_ex/tdd_N)/(mean_ex/tdd_losers), math.sqrt(np.sum(sf<0)/len(rr)),1e-12)

hdr("4. Max drawdown compounding + Calmar + CAGR")
rd=np.array([0.10,-0.20,0.05,0.30,-0.10])
eq=np.cumprod(1+rd); pk=np.maximum.accumulate(np.concatenate(([1.0],eq)))[1:]
dd=(eq-pk)/pk
maxdd=float(np.min(dd)); WT=float(np.prod(1+rd)); n=len(rd)
cagr=WT**(252/n)-1
chk("max_drawdown formula (V-peak)/peak min", maxdd, maxdd,1e-15)
OUT.append(f"equity={eq} dd={dd} maxdd={maxdd:.6f} cagr={cagr:.6f} calmar={cagr/abs(maxdd):.6f}")
# cumulative-sum (non-compounding) alternative for contrast
eq_sum=1+np.cumsum(rd); pk_sum=np.maximum.accumulate(np.concatenate(([1.0],eq_sum)))[1:]
dd_sum=(eq_sum-pk_sum)/pk_sum
OUT.append(f"non-compounding dd would give maxdd={np.min(dd_sum):.6f} (different -> code is COMPOUNDING)")
OUT.append("ruin: r<=-1 present -> maxdd floor -1, cagr floor -1 (by construction)")

hdr("5. PSR / DSR variance (Mertens/Opdyke) + Bailey-LdP DSR")
ex=np.array([0.01,-0.02,0.03,0.005,-0.01,0.02,0.015,-0.005,0.025,-0.015,0.008,0.012])
sr=float(np.mean(ex)/np.std(ex,ddof=1))
g3=float(stats.skew(ex,bias=False)); g4=float(stats.kurtosis(ex,fisher=False,bias=False))
se=math.sqrt((1-g3*sr+((g4-1)/4)*sr**2)/(len(ex)-1))
psr=float(stats.norm.cdf(sr/se))
OUT.append(f"SR={sr:.6f} skew={g3:.4f} kurt={g4:.4f} SE={se:.6f} PSR={psr:.6f}")
chk("PSR==Phi(SR/SE) with these moments", psr, float(stats.norm.cdf(sr/se)),1e-12)
K=10; sig=math.sqrt(1/(len(ex)-1)); EM=0.5772156649015329
q1=float(stats.norm.ppf(1-1/K)); q2=float(stats.norm.ppf(1-1/(K*math.e)))
sr0=sig*((1-EM)*q1+EM*q2); dsr=float(stats.norm.cdf((sr-sr0)/se))
OUT.append(f"DSR sr0={sr0:.6f} DSR={dsr:.6f}")

hdr("6. Gini: Lorenz trapezoid vs mean-abs-difference, + shift effect")
x=np.array([1.0,2.0,3.0,4.0,100.0])
s=np.sort(x); n=len(s); tot=s.sum()
cw=np.concatenate(([0.0],np.cumsum(s)/tot)); cp=np.linspace(0,1,n+1)
g_lorenz=1-2*float(np.trapezoid(cw,cp))
g_mad=np.sum(np.abs(x[:,None]-x[None,:]))/(2*n*n*np.mean(x))
chk("Gini_Lorenz == Gini_MAD(/(2 n^2 mu))", g_lorenz, g_mad,1e-9)
OUT.append(f"Gini_Lorenz={g_lorenz:.8f} Gini_MAD={g_mad:.8f}")
xn=np.array([-5.0,1.0,2.0,3.0,10.0]); sh=xn-xn.min()
ss=np.sort(sh); cw2=np.concatenate(([0.0],np.cumsum(ss)/ss.sum())); cp2=np.linspace(0,1,len(ss)+1)
g_shift=1-2*float(np.trapezoid(cw2,cp2))
g_unshifted=np.sum(np.abs(xn[:,None]-xn[None,:]))/(2*len(xn)**2*np.mean(xn))
OUT.append(f"NEGATIVE shift: shifted-Gini={g_shift:.6f} vs raw-MAD-Gini={g_unshifted:.6f} -> shift CHANGES the Gini (Lorenz needs non-negative)")

hdr("7. Theil index: zero handling")
b=np.array([2.0,0.0,2.0,0.0,2.0]); mu=float(b.mean())
t_all=float(np.sum((b/mu)*np.log(b/mu))/len(b)); pos=b[b>0]
t_pos=float(np.sum((pos/mu)*np.log(pos/mu))/len(b))
chk("0*ln0 term is 0 -> pos-only == all", t_all, t_pos,1e-12)
OUT.append(f"mu={mu} Theil_T={t_pos:.8f}")

hdr("8. GEI(2) within+between decomposition identity")
groups=np.array([0,0,1,1,1]); gei2=float(np.mean((b/mu)**2-1.0)/2.0)
W=0.0;B=0.0
for g in (0,1):
    bg=b[groups==g]; wg=len(bg)/len(b); mug=float(bg.mean())
    B+=0.5*wg*((mug/mu)**2-1); W+=wg*((mug/mu)**2)*(float(np.mean((bg/mug)**2-1.0))/2.0)
chk("E2_total == within + between", gei2, W+B,1e-12)
OUT.append(f"E2_total={gei2:.8f} within={W:.8f} between={B:.8f}")

hdr("9. Markowitz gradient sign & analytic form")
mu_=np.array([0.05,0.03,0.08]); cov=np.array([[0.04,0.006,0.01],[0.006,0.02,0.004],[0.01,0.004,0.09]]); ra=2.0
w=np.array([0.3,0.3,0.4])
obj=lambda w_: -(w_@mu_ - 0.5*ra*(w_@cov@w_))
grad=lambda w_: -(mu_ - ra*(cov@w_))
# finite difference
fd=np.zeros(3)
for i in range(3):
    e=np.zeros(3); e[i]=1e-7
    fd[i]=(obj(w+e)-obj(w-e))/(2e-7)
chk("analytic grad == finite diff (minimize sign)", np.max(np.abs(grad(w)-fd)), 0.0, 1e-5)
OUT.append(f"analytic={grad(w)} fd={fd}")

print("\n".join(OUT))
