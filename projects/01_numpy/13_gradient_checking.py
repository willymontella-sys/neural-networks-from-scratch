import numpy as np

def predict(x, w, b):
    y=w*x+b
    return y

def mse(y_pred,y_true):
    assert y_pred.shape == y_true.shape
    loss=np.mean((y_pred-y_true)**2)
    return loss

def gradient(x, y, w, b):
    y_pred=predict(x,w,b)
    e=y_pred-y
    dL_dw=2*np.mean(x * e)
    dL_db=2*np.mean(e)
    grad_L=np.array([dL_dw,dL_db])
    return grad_L


def compute_loss(x, y_true, w, b):
    y_pred=predict(x,w,b)
    loss=mse(y_pred,y_true)
    return loss

def numerical_gradient(x, y_true, w, b, epsilon):
    w_new=w+epsilon
    loss_plus=compute_loss(x,y_true,w_new,b)
    w_new=w-epsilon
    loss_minus=compute_loss(x,y_true,w_new,b)
    der_loss_w=(loss_plus-loss_minus)/(2*epsilon)
    b_new=b+epsilon
    loss_plus=compute_loss(x,y_true,w,b_new)
    b_new=b-epsilon
    loss_minus=compute_loss(x,y_true,w,b_new)
    der_loss_b=(loss_plus-loss_minus)/(2*epsilon)
    num_grad=np.array([der_loss_w,der_loss_b])
    return num_grad


x = np.array([0.0, 1.0, 2.0, 3.0])
y_true = np.array([1.0, 3.0, 5.0, 7.0])

w=0
b=0
loss=compute_loss(x,y_true,w,b)
assert np.isclose(loss,21)

w=2
b=1
loss=compute_loss(x,y_true,w,b)
assert np.isclose(loss,0)

w=1.7
b=0.8
loss=compute_loss(x,y_true,w,b)
assert np.isclose(loss,0.535)

w=0
b=0
epsilon=0.01
num_grad=numerical_gradient(x, y_true, w, b, epsilon)
grad=gradient(x,y_true,w,b)
print("Gradient: ",grad)
print("Numerical gradient: ",num_grad)
assert num_grad.shape == (2,)
assert np.allclose(grad,[-17,-8],rtol=0, atol=1e-10)
assert np.allclose(grad,num_grad,rtol=0, atol=1e-10)

w=2
b=1
epsilon=0.01
num_grad=numerical_gradient(x, y_true, w, b, epsilon)
grad=gradient(x,y_true,w,b)
print("Gradient: ",grad)
print("Numerical gradient: ",num_grad)
assert num_grad.shape == (2,)
assert np.allclose(grad,[0,0],rtol=0, atol=1e-10)
assert np.allclose(grad,num_grad,rtol=0, atol=1e-10)

w=1.7
b=0.8
epsilon=0.01
num_grad=numerical_gradient(x, y_true, w, b, epsilon)
grad=gradient(x,y_true,w,b)
print("Gradient: ",grad)
print("Numerical gradient: ",num_grad)
assert num_grad.shape == (2,)
assert np.allclose(grad,[-2.7, -1.3],rtol=0, atol=1e-10)
assert np.allclose(grad,num_grad,rtol=0, atol=1e-10)
print("ALL GRADIENT CHECKING TESTS PASSED")