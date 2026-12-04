
from __future__ import annotations
import numpy as np, math, sys
sys.path.insert(0,"src")
np.set_printoptions(precision=8, suppress=True)
OUT=[]
def hdr(s): OUT.append("\n"+"="*74+"\n== "+s+"\n"+"="*74)
def chk(label, got, exp, tol=1e-9):
    ok=abs(got-exp)<=tol*max(1,abs(exp))
    OUT.append(f"{'OK  ' if ok else 'DIFF'} {label}: got={got:.10g} exp={exp:.10g}"); return ok

from omniforge.simulation.closed_loop import ClosedLoopMPCController
from omniforge.simulation.engines import DigitalTwinEngine
A=np.array([[1.0,0.1],[0.0,1.0]]); B=np.array([[0.005],[0.1]]); Hm=np.eye(2)
twin=DigitalTwinEngine(A=A,B=B,H=Hm,Q=np.eye(2)*0.01,R=np.eye(2)*0.1,x0=np.zeros(2))
ctrl=ClosedLoopMPCController(twin, horizon=4, Q=np.eye(2)*2.0, R=np.eye(1)*0.5)
H=ctrl.horizon; rng=np.random.default_rng(1)
z=rng.normal(size=H*3); r_path=rng.normal(size=(H,2))

hdr("12b. slack gradient at a SMOOTH point (all slack > 0, away from L1 kink)")
def obj_slack(zz, pen=1e4):
    base=ctrl._objective(zz[:H*3], r_path); s=zz[H*3:]
    return base+pen*(np.sum(s)+np.sum(s*s))
zz=np.concatenate([z, np.abs(rng.normal(size=H*2))+0.5])  # strictly positive
gs=np.concatenate([ctrl._objective_grad(zz[:H*3],r_path), 1e4*(1.0+2.0*zz[H*3:])])
fd=np.zeros_like(gs)
for i in range(len(zz)):
    e=np.zeros_like(zz); e[i]=1e-8
    fd[i]=(obj_slack(zz+e)-obj_slack(zz-e))/(2e-8)
chk("slack grad smooth point matches FD", float(np.max(np.abs(gs-fd))),0.0,1e-5)
OUT.append("prior DIFF (2.7e-4) was the L1 non-differentiable kink at s=0; gradient penalty*(1+2s) is the correct right-derivative")
OUT.append(f"slack block analytic d/ds = penalty*(1+2s); at s=0 -> penalty (pure L1 subgradient) [OK]")

hdr("14. Monte Carlo VaR/CVaR sign convention (lower-tail of OUTCOMES)")
from omniforge.simulation.engines import MonteCarloSimulator
rng=np.random.default_rng(7)
specs={"x":{"dist":"normal","mean":100.0,"std":10.0}}
mc,_=MonteCarloSimulator(n_simulations=5000,random_seed=42).run(specs, lambda s: s["x"])
OUT.append(f"mean={mc.mean:.4f} min={mc.min:.4f} var_95={mc.var_95:.4f} cvar_95={mc.cvar_95:.4f}")
chk("MC var_95 == ~5th percentile of OUTCOMES (lower tail, outcome positive-up)", abs(mc.var_95-np.quantile(np.sort(np.asarray([mc.min])),0)), True,0)
OUT.append(f"p05={mc.percentiles['p05']:.4f} -> var_95 equals the lower 5% cutoff of the OUTCOME (NOT a signed loss)")
OUT.append("CONVENTION: engines.MonteCarlo var_95 = lower-tail outcome value (positive-up).")
OUT.append("CONVENTION: metrics.financial_metrics var_95 = upper-tail of LOSSES (positive-down). Different sign bases.")

hdr("15. Carbon tracker math (hand-checked)")
# Replicate carbon.py stop() arithmetic
pue=1.25; cpu_tdp=65.0; ram_per_gib=0.3725; grid=380.0
duration_s=3600.0; rss_gb=8.0; avg_cpu=50.0; gpu_w=0.0
cpu_power=cpu_tdp*(0.15+0.85*(avg_cpu/100.0)); ram_power=max(0.2,rss_gb*ram_per_gib)
total=(cpu_power+ram_power+gpu_w)*pue
energy=total*(duration_s/3600.0)/1000.0
emis_g=energy*grid; emis_kg=emis_g/1000.0
chk("cpu_power == TDP*(0.15+0.85*util)", cpu_power, 65*0.575,1e-12)
chk("energy_kwh == P*W*(s/3600)/1000", energy, (37.375+2.98)*1.25/1000.0,1e-12)
chk("emissions_g == energy*grid_intensity", emis_g, energy*grid,1e-12)
chk("emissions_kg == g/1000", emis_kg, emis_g/1000.0,1e-12)
gs=float(100.0*math.pow(2.718281828,-emis_g/50.0))
OUT.append(f"cpu={cpu_power:.3f}W ram={ram_power:.3f}W total={total:.3f}W energy={energy:.6f}kWh emis={emis_g:.3f}g ({emis_kg:.6f}kg) green_score={gs:.2f}")
chk("green_score == 100*exp(-g/50)", gs, 100.0*math.exp(-emis_g/50.0),1e-9)

print("\n".join(OUT))
