import numpy as np
import deepxde as dde
import paddle
import matplotlib.pyplot as plt

if paddle.device.is_compiled_with_cuda():
    paddle.device.set_device("gpu")

e = 1e8  # 杨氏模量
beta = 6.2e-7  # 体积膨胀系数
d = 2.78e-15  # 扩散系数
c0=1e5
n=0.062
l=3e-7

def pde(x, y):
        u, c = y[:, 0:1], y[:, 1:2]
        du_x = dde.grad.jacobian(y, x, i=0, j=0)
        dc_x = dde.grad.jacobian(y, x, i=1, j=0)
        dc_t = dde.grad.jacobian(y, x, i=1, j=1)          
        du_xt = dde.grad.hessian(y, x,component=0,i=0,j=1)
        dc_xx = dde.grad.hessian(y, x,component=1,i=0, j=0)
        stress_equation = du_x-n*c+(du_xt+n*dc_t)*(14.05-8.4e-3*(du_x-beta*c)+2.79e-6*(du_xt-beta*dc_t)*(du_xt-beta*dc_t))*d
        diffusion_equation = dc_xx-dc_t
        return [stress_equation, diffusion_equation]
          
def boundary_0(x, on_boundary):
        return on_boundary and np.isclose(x[0], 0)  
    
def boundary_1(x, on_boundary):
        return on_boundary and np.isclose(x[0], 1)         
    
def stress_bc_0(x):
        return 0
    

def diffusion_bc_0(x):
        return  0.0
def diffusion_bc_1(x):
        return  1.0
 
    
geom = dde.geometry.Interval(0, 1)
timedomain = dde.geometry.TimeDomain(0, 1)                                      
geomtime = dde.geometry.GeometryXTime(geom, timedomain)
    
bc_0_stress = dde.DirichletBC(geomtime, stress_bc_0, boundary_0,component=0)
bc_0_diffusion = dde.NeumannBC(geomtime, diffusion_bc_0, boundary_0,component=1)
bc_1_diffusion = dde.DirichletBC(geomtime, diffusion_bc_1, boundary_1,component=1)
                                                                                       
    
def fun1(x):
        return  0

ic_stress = dde.IC(geomtime, fun1, lambda _, on_initial: on_initial,component=0)
ic_diffusion = dde.IC(geomtime, fun1, lambda _, on_initial: on_initial,component=1)


data = dde.data.TimePDE(
        geomtime, pde, [bc_0_stress, bc_0_diffusion, bc_1_diffusion, ic_stress, ic_diffusion], num_domain=7500, num_boundary=250, num_initial=250
    )

net = dde.maps.FNN([2] + [50] * 3 + [2], "tanh", "Glorot uniform")                 
model = dde.Model(data, net)

model.compile ("adam", lr=1e-3, loss_weights = [1, 1, 1, 10, 10, 10, 10] )                                                    
model.train(iterations=50000 )
model.compile("L-BFGS",loss_weights = [1, 1, 1, 10, 10, 10, 10])
losshistory, train_state = model.train()
dde.saveplot(losshistory, train_state, issave=True, isplot=True)



