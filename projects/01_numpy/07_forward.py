import numpy as np


def relu(x):
    risultato=np.maximum(x,0)
    return risultato

def layer(x,W,b):
    s=W @ x
    z=s+b
    y=relu(z)
    return y

def forward(x,W1,b1,W2,b2):
    h_forward= layer(x,W1,b1)
    e_forward=layer(h_forward,W2,b2)
    return e_forward

x=np.array([2,-1,3])
W1=np.array([[0.5,1,-0.5],[1,-1,0.5],[-1,0.5,1],[0.5,0.5,0.5]])
W2=np.array([[1,0.5,-1,2],[-1,-0.5,1,0.5]])
b1=np.array([0.2,-0.5,0.1,-1])
b2=np.array([0.5,-0.5])
h=layer(x,W1,b1)
y=layer(h,W2,b2)
print("h: ",h)
print("y: ",y)
assert np.allclose(h, [0,4.,0.6,1])
assert h.shape == (4,)
assert h.ndim == 1

print("TEST HIDDEN LAYER OK")

assert np.allclose(y, [3.9,0])
assert W2.shape == (2,4)
assert b2.shape == (2,)
assert y.shape == (2,)
assert y.ndim == 1
print("TEST OUTPUT LAYER OK")
y_forward=forward(x,W1,b1,W2,b2)
assert np.allclose(y_forward, [3.9,0])
assert y_forward.shape == (2,)
assert y_forward.ndim == 1
print("TEST FORWARD FUNCTION OK")
