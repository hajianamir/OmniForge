
import numpy as np
from scipy.optimize import approx_fprime

# Reproduce EXACTLY the MPC objective + gradient from simulation/closed_loop.py lines 203-216
rng = np.random.default_rng(42)
nx, nu, H = 3, 2, 5
Q = rng.normal(size=(nx,nx)); Q = Q@Q.T  # symmetric PSD-ish
R = rng.normal(size=(nu,nu)); R = R@R.T
X = rng.normal(size=(H,nx)); U = rng.normal(size=(H,nu)); r_path = rng.normal(size=(H,nx))

def objective(U,X):
    tracking = X - r_path
    q = np.sum((tracking @ Q) * tracking)
    rc = np.sum((U @ R) * U)
    return q + rc

def grad(U,X):
    tracking = X - r_path
    grad_X = tracking @ (Q + Q.T)
    grad_U = U @ (R + R.T)
    return grad_U, grad_X

# numerical gradient of objective wrt U (flattened) and X (flattened), holding the other fixed
Uf = U.ravel().copy(); Xf = X.ravel().copy()
def f_U(u): 
    return objective(u.reshape(H,nu), X)
num_gU = approx_fprime(Uf, f_U, 1e-7).reshape(H,nu)
ana_gU, _ = grad(U,X)
print("U-gradient max abs diff:", np.abs(num_gU-ana_gU).max())

def f_X(x):
    return objective(U, x.reshape(H,nx))
num_gX = approx_fprime(Xf, f_X, 1e-7).reshape(H,nx)
_, ana_gX = grad(U,X)
print("X-gradient max abs diff:", np.abs(num_gX-ana_gX).max())

# MPC soft-slack penalty gradient check (lines 277-286): pen = P*(sum(s)+sum(s^2)); dpen/ds = P*(1+2s)
P = 1e4
s = rng.random(10)*0.5
def pen(sv): return P*(np.sum(sv)+np.sum(sv*sv))
num_gps = approx_fprime(s, pen, 1e-7)
ana_gps = P*(1.0 + 2.0*s)
print("slack-gradient max abs diff:", np.abs(num_gps-ana_gps).max())
print("ALL MPC GRADIENT CHECKS:", "PASS" if (np.abs(num_gU-ana_gU).max()<1e-4 and np.abs(num_gX-ana_gX).max()<1e-4 and np.abs(num_gps-ana_gps).max()<1e-3) else "FAIL")
