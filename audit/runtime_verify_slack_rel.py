
import numpy as np
from scipy.optimize import approx_fprime
rng = np.random.default_rng(42)
P = 1e4
s = rng.random(10)*0.5
def pen(sv): return P*(np.sum(sv)+np.sum(sv*sv))
num = approx_fprime(s, pen, 1e-7)
ana = P*(1.0 + 2.0*s)
rel = np.abs(num-ana)/np.abs(ana)
print("slack gradient RELATIVE max err:", rel.max())
print("PASS (relative)" if rel.max()<1e-5 else "FAIL")
