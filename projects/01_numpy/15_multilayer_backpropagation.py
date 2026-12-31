import numpy as np

def relu_derivative(z) :
    der_ReLU_z = z > 0
    der_ReLU_z=der_ReLU_z.astype(float)
    return der_ReLU_z

def forward(x, W1, b1, W2, b2):
    z1=W1 @ x +b1
    h=np.maximum(z1,0)
    z2= W2 @ h + b2
    a=np.maximum(z2,0)
    return z1, h, z2, a

def mse(a,y) :
    assert y.shape == a.shape
    loss=np.mean((a-y)**2)
    return loss

def backward(x, W1, W2, z1, h, z2, a, y):
    dL_da=(2*(a-y))/a.size
    delta2=dL_da*relu_derivative(z2)
    dL_dW2=np.outer(delta2, h)
    dL_db2 = delta2
    dL_dh = W2.T @ delta2
    delta1 = dL_dh * relu_derivative(z1)
    dL_dW1 = np.outer(delta1, x)
    dL_db1 = delta1
    dL_dx = W1.T @ delta1
    return dL_da,delta2,dL_dW2,dL_db2,dL_dh,delta1,dL_dW1,dL_db1,dL_dx

def compute_loss(x, W1, b1, W2, b2, y):
    z1,h,z2,a=forward(x, W1, b1, W2, b2)
    loss=mse(a,y)
    return loss

def numerical_gradient(f, parameter, epsilon):

    num_grad=np.zeros_like(parameter)
    for index in np.ndindex(parameter.shape):
        param_plus = parameter.copy()
        param_minus = parameter.copy()
        param_plus[index]=parameter[index]+epsilon
        param_minus[index]=parameter[index]-epsilon
        loss_plus=f(param_plus)
        loss_minus=f(param_minus)
        num_grad[index]=(loss_plus-loss_minus)/(2*epsilon)
    return num_grad


x = np.array([2.0, -1.0, 3.0])

W1 = np.array([
    [0.5, 1, -0.5],
    [1, -1, 0.5],
    [-1, 0.5, 1],
    [0.5, 0.5, 0.5]
])

b1 = np.array([0.2, -0.5, 0.1, -1])

W2 = np.array([
    [1, 0.5, -1, 2],
    [-1, -0.5, 1, 0.5]
])

b2 = np.array([0.5, -0.5])

y = np.array([3.0, 2.0])

z1,h,z2,a=forward(x, W1, b1, W2, b2)
print("z1: ",z1)
print("h: ",h)
print("z2: ",z2)
print("a: ",a)
loss=mse(a,y)
print("loss: ",loss)
assert np.allclose(z1,[-1.3,4,0.6,1])
assert np.allclose(h,[0,4,0.6,1])
assert np.allclose(z2,[3.9,-1.4])
assert np.allclose(a,[3.9,0])
assert np.isclose(loss,2.405)
assert z1.shape == (4,)
assert h.shape == (4,)
assert z2.shape == (2,)
assert a.shape == (2,)
print("TEST MULTILAYER FORWARD OK.")

dL_da,delta2,dL_dW2,dL_db2,dL_dh,delta1,dL_dW1,dL_db1,dL_dx=backward(x,W1,W2,z1,h,z2,a,y)
print("dL_da: ",dL_da)
print("delta2: ",delta2)
print("dL_dW2: ",dL_dW2)
print("dL_db2: ",dL_db2)
print("dL_dh: ",dL_dh)
assert dL_da.shape == (2,)
assert delta2.shape == (2,)
assert dL_dW2.shape == (2,4)
assert dL_db2.shape == (2,)
assert dL_dh.shape == (4,)
assert np.allclose(dL_da,[0.9,-2],rtol=0,atol=1e-10)
assert np.allclose(delta2,[0.9,0],rtol=0,atol=1e-10)
assert np.allclose(dL_dW2,[[ 0,3.6,0.54,0.9],[-0., -0.,-0.,-0.]],rtol=0,atol=1e-10)
assert np.allclose(dL_db2,delta2,rtol=0,atol=1e-10)
assert np.allclose(dL_dh,[ 0.9,0.45,-0.9,1.8 ],rtol=0,atol=1e-10)

print("TEST OUTPUT LAYER BACKPROPAGATION OK")
print("delta1: ",delta1)
print("dL_dW1: ",dL_dW1)
print("dL_db1: ",dL_db1)
print("dL_dx: ",dL_dx)
assert delta1.shape == (4,)
assert dL_dW1.shape == (4,3)
assert dL_db1.shape == (4,)
assert dL_dx.shape == (3,)
assert np.allclose(delta1,[0,0.45,-0.9,1.8],rtol=0,atol=1e-10)
assert np.allclose(dL_dW1,[[0,0,0],[ 0.9,-0.45,1.35],[-1.8,0.9,-2.7],[3.6,-1.8,5.4]],rtol=0,atol=1e-10)
assert np.allclose(dL_db1,delta1,rtol=0,atol=1e-10)
assert np.allclose(dL_dx,[2.25,0.,0.225],rtol=0,atol=1e-10)
print("TEST HIDDEN LAYER BACKPROPAGATION OK")
loss=compute_loss(x, W1, b1, W2, b2, y)
print("loss: ",loss)
assert np.isclose(loss,2.405)
epsilon = 1e-5

f_W1 = lambda p: compute_loss(x, p, b1, W2, b2, y)
f_b1 = lambda p: compute_loss(x, W1, p, W2, b2, y)
f_W2 = lambda p: compute_loss(x, W1, b1, p, b2, y)
f_b2 = lambda p: compute_loss(x, W1, b1, W2, p, y)
num_der_W1 = numerical_gradient(f_W1, W1, epsilon)
print("num_der_W1: ",num_der_W1)
assert num_der_W1.shape == W1.shape
assert np.allclose(num_der_W1,dL_dW1,rtol=0,atol=1e-8)
E_max_W1=np.max(np.abs(dL_dW1-num_der_W1))
print("E_max_W1: ",E_max_W1)

num_der_b1 = numerical_gradient(f_b1, b1, epsilon)
print("num_der_b1: ",num_der_b1)
assert num_der_b1.shape == b1.shape
assert np.allclose(num_der_b1,dL_db1,rtol=0,atol=1e-8)
E_max_b1=np.max(np.abs(dL_db1-num_der_b1))
print("E_max_b1: ",E_max_b1)

num_der_W2 = numerical_gradient(f_W2, W2, epsilon)
print("num_der_W2: ",num_der_W2)
assert num_der_W2.shape == W2.shape
assert np.allclose(num_der_W2,dL_dW2,rtol=0,atol=1e-8)
E_max_W2=np.max(np.abs(dL_dW2-num_der_W2))
print("E_max_W2: ",E_max_W2)

num_der_b2 = numerical_gradient(f_b2, b2, epsilon)
print("num_der_b2: ",num_der_b2)
assert num_der_b2.shape == b2.shape
assert np.allclose(num_der_b2,dL_db2,rtol=0,atol=1e-8)
E_max_b2=np.max(np.abs(dL_db2-num_der_b2))
print("E_max_b2: ",E_max_b2)


print("ALL MULTILAYER GRADIENT CHECKS PASSED")