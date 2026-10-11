import time
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt
import jax.numpy as jnp
import os
import numpy as np
from jax import jit, grad, vmap, jacfwd
from jax.scipy.stats import gaussian_kde as kde
from jax.scipy.stats import multivariate_normal as mvn
import jax
cpu = jax.devices("cpu")[0]
try:
    gpu = jax.devices("cuda")[0]
except:
    gpu = cpu
jnp.set_printoptions(precision=4)

from lqrax import LQR
import ott 
from ott.geometry import pointcloud
from ott.geometry.costs import PNormP
from ott.tools.sinkhorn_divergence import sinkhorn_divergence
def utraj(dt,tsteps,_x0,data):
    T = dt * tsteps
    x_mean = jnp.mean(data[:, 0])
    y_mean = jnp.mean(data[:, 1])
    x0 = jnp.array([
        _x0[0],
        _x0[1],
        2.0 * (x_mean-_x0[0]) / T,
        2.0 * (y_mean-_x0[1]) / T,
    ])
    u_traj = jnp.zeros((tsteps, 2))
    return x0,u_traj

def sinkhorn_div(x_samples, data):
    """Return the OT cost and OT output given a geometry"""
    eps = 0.01
    cost_fn = PNormP(p=1)
    
    # 获取 sinkhorn_divergence 的结果
    result = sinkhorn_divergence(
        pointcloud.PointCloud,
        x_samples[:,:2],
        data[:,:2],
        cost_fn=cost_fn,
        epsilon=eps
    )
    
    # 直接取元组的第一个元素
    sinkhorn_cost = result[0]
    
    return sinkhorn_cost * 1e3

class PointMassLQR(LQR):
    def __init__(self, dt, x_dim, u_dim, Q, R):
        super().__init__(dt, x_dim, u_dim, Q, R)

    def dyn(self, xt, ut):
        return jnp.array([xt[2], xt[3], ut[0], ut[1]])


def sinkhorn(dt,tsteps,start,data,x_dim,u_dim,Q,R,z0,step_size,num_iters):
    
    pointmass_lqr = PointMassLQR(dt, x_dim, u_dim, Q, R)
    linearize_dyn = jit(pointmass_lqr.linearize_dyn, device=cpu)
    x0,u_traj = utraj(dt,tsteps,start,data)
    x_traj, A_traj, B_traj = linearize_dyn(x0, u_traj)
    solve_lqr = jit(pointmass_lqr.solve, device=cpu)
    
    sinkhorn_grad_local = jit(lambda _xs: -1.0 * grad(sinkhorn_div)(_xs,data), device=gpu)
    sinkhorn_dx_traj = sinkhorn_grad_local(x_traj)
    sinkhorn_dx_traj = np.array(sinkhorn_dx_traj)
    x_traj_list = []
    for i in tqdm(range(num_iters)):
        x_traj, A_traj, B_traj = linearize_dyn(x0, u_traj)
        sinkhorn_dx_traj = sinkhorn_grad_local(x_traj)
        v_traj, z_traj = solve_lqr(z0, A_traj, B_traj, sinkhorn_dx_traj)
        u_traj += step_size * v_traj
        x_traj_list.append(np.array(x_traj))
    final_x_traj = pointmass_lqr.traj_sim(x0, u_traj)
    x_traj_list.append(final_x_traj)
    x_traj_list = np.array(x_traj_list)
    return x_traj_list
