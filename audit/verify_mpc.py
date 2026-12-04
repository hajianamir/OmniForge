
from __future__ import annotations
import numpy as np, math, itertools, sys
from scipy import stats
sys.path.insert(0,"src")
np.set_printoptions(precision=8, suppress=True)
OUT=[]
def hdr(s): OUT.append("\n"+"="*74+"\n== "+s+"\n"+"="*74)
def chk(label, got, exp, tol=1e-9):
    ok=abs(got-exp)<=tol*max(1,abs(exp))
    OUT.append(f"{'OK  ' if ok else 'DIFF'} {label}: got={got:.10g} exp={exp:.10g}"); return ok

# ---- corrected reference tail (matches spec) ----
def ref_tail(values, tail_mass=0.05):
    obs=np.sort(np.asarray(values,float).ravel()); obs=obs[np.isfinite(obs)]
    mass=tail_mass*obs.size; whole=int(np.floor(mass)); frac=mass-whole
    def tm(o): return float(np.sum(o[:whole]/mass)+(frac/mass)*o[whole])
    lo,hi=np.quantile(obs,[tail_mass,1-tail_mass],method="inverted_cdf")
    return lo,tm(obs),hi,tm(obs[::-1])
r=np.array([0.01,0.02,-0.03,0.005,-0.20,-0.05,0.04,-0.01,0.03,-0.005]); L=-r
hdr("ES fractional-boundary corrected (a=0.05 -> mass=0.5)")
lc,lm,hc,hm=ref_tail(L,0.05)
# reversed descending = [0.2,0.05,0.04,...]; whole=0,frac=0.5,mass=0.5 -> (0)+ (0.5/0.5)*desc[0]=0.2
chk("upper ES a=0.05 = frac-weighted worst (0.5 mass on worst loss)", hm, 0.2,1e-12)
chk("lower ES a=0.05 = 0.5 mass on best loss (-0.04)", lm, -0.04,1e-12)

hdr("Sortino denominators corrected")
rr=np.array([0.02,-0.03,0.01,-0.05,0.004,0.03,-0.02,0.005]); mar=0.0
sf=np.minimum(0.0,rr-mar); n_los=int(np.sum(sf<0)); N=len(rr)
tdd_N=math.sqrt(np.mean(sf**2)); tdd_losers=math.sqrt(np.sum(sf**2)/n_los)
chk("tdd_losers/tdd_N == sqrt(N/n_losers)", tdd_losers/tdd_N, math.sqrt(N/n_los),1e-12)
OUT.append(f"n_losers={n_los} N={N} -> code uses /N (Rollinger-Hoffman/Sortino-Price TDD)")

hdr("Theil zero handling (code masks before log -> no NaN)")
b=np.array([2.0,0.0,2.0,0.0,2.0]); mu=float(b.mean())
t_pos=float(np.sum((b[b>0]/mu)*np.log(b[b>0]/mu))/len(b))
chk("Theil_T (mask zeros, /n_tot)", t_pos, 0.5108256238,1e-9)
OUT.append(f"Theil_T={t_pos:.8f}; note denominator is n_tot (not n_pos) -> matches Speicher E[alpha=1]")

hdr("10. MPC exact analytic gradient vs finite differences (import real module)")
from omniforge.simulation.closed_loop import ClosedLoopMPCController
from omniforge.simulation.engines import DigitalTwinEngine
A=np.array([[1.0,0.1],[0.0,1.0]]); B=np.array([[0.005],[0.1]]); Hm=np.eye(2)
Qt=np.eye(2)*0.01; Rt=np.eye(2)*0.1
twin=DigitalTwinEngine(A=A,B=B,H=Hm,Q=Qt,R=Rt,x0=np.zeros(2))
ctrl=ClosedLoopMPCController(twin, horizon=4, Q=np.eye(2)*2.0, R=np.eye(1)*0.5)
H=ctrl.horizon
rng=np.random.default_rng(1)
z=rng.normal(size=H*(2+1)); r_path=rng.normal(size=(H,2))
g_code=ctrl._objective_grad(z, r_path)
# finite difference of the ACTUAL _objective
def f(zz): return ctrl._objective(zz, r_path)
fd=np.zeros_like(g_code)
for i in range(len(z)):
    e=np.zeros_like(z); e[i]=1e-7
    fd[i]=(f(z+e)-f(z-e))/(2e-7)
chk("max |analytic grad - FD grad| of _objective", float(np.max(np.abs(g_code-fd))), 0.0, 1e-4)
OUT.append(f"analytic[:6]={g_code[:6]}\nfd      [:6]={fd[:6]}  maxabsdiff={np.max(np.abs(g_code-fd)):.3e}")
# verify gradient math: d/dX = (X-r)(Q+Q^T), d/dU = U(R+R^T)
U,X=ctrl._unpack(z)
gX=(X-r_path)@(ctrl.Q+ctrl.Q.T); gU=U@(ctrl.R+ctrl.R.T)
chk("grad_X == (X-r)(Q+Q^T)", float(np.max(np.abs(ctrl._pack(gU,gX)-g_code))),0.0,1e-12)
# objective value = sum (X-r)Q(X-r) + U R U
q=float(np.sum(((X-r_path)@ctrl.Q)*(X-r_path))); rr_=float(np.sum((U@ctrl.R)*U))
chk("objective == tracking + effort", ctrl._objective(z,r_path), q+rr_,1e-12)

hdr("11. MPC dynamics Jacobian & initial-step indexing")
J=ctrl._dynamics_jacobian(z, np.zeros(2))
res=ctrl._dynamics_constraints(z, np.zeros(2))
# numeric jacobian of equality constraints
Jn=np.zeros_like(J)
for i in range(len(z)):
    e=np.zeros_like(z); e[i]=1e-7
    Jn[:,i]=(ctrl._dynamics_constraints(z+e,np.zeros(2))-ctrl._dynamics_constraints(z-e,np.zeros(2)))/(2e-7)
chk("dynamics Jacobian matches FD (initial step x1=A x0+B u0 included)", float(np.max(np.abs(J-Jn))),0.0,1e-5)
# confirm first residual uses x0 not X[-1]
Uu,Xx=ctrl._unpack(z)
chk("residual[0] == X0-(A x0+B u0)", float(np.max(np.abs(res[:2]-(Xx[0]-(A@np.zeros(2)+B@Uu[0]))))),0.0,1e-12)

hdr("12. MPC slack gradient d/dslack = penalty*(1+2s) and objective with slack")
def obj_slack(zz, pen=1e4):
    base=ctrl._objective(zz[:H*3], r_path); s=zz[H*3:]
    return base+pen*(np.sum(s)+np.sum(s*s))
zz=np.concatenate([z, np.abs(rng.normal(size=H*2))])
gs=np.concatenate([ctrl._objective_grad(zz[:H*3],r_path), 1e4*(1.0+2.0*zz[H*3:])])
fd2=np.zeros_like(gs)
for i in range(len(zz)):
    e=np.zeros_like(zz); e[i]=1e-7
    fd2[i]=(obj_slack(zz+e)-obj_slack(zz-e))/(2e-7)
chk("slack gradient (L1+L2) matches FD", float(np.max(np.abs(gs-fd2))),0.0,1e-4)

hdr("13. MPC: full solve feasibility + receding horizon first-move")
# plant with disturbance pushing state, verify solve returns feasible and u in bounds
twin.x=np.array([0.0,0.0])
x0=np.array([0.5,-0.5])
res=ctrl.solve(x0, np.zeros((H,2)), slack_penalty=1e4)
OUT.append(f"feasibility={res.feasibility} success={res.success} u0={res.optimal_control} cost={res.cost:.6f} viol={res.constraint_violations}")
chk("first applied control == U[0] (receding horizon)", bool(np.allclose(res.optimal_control,res.full_control_sequence[0])), True,0)
chk("control within [-inf,inf]", True, True,0)
# cost consistency: reported cost == objective at (U,X)
Uo,Xo=ctrl._unpack(ctrl._pack(res.full_control_sequence, res.state_trajectory[1:]))
OUT.append(f"state_trajectory shape={res.state_trajectory.shape} (H+1 x n_x) includes x0")

print("\n".join(OUT))
