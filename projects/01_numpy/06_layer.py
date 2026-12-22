import numpy as np

def relu(x):
    risultato=np.maximum(x,0)
    return risultato

def layer(x,W,b):
    s=W @ x
    z=s+b
    y=relu(z)
    return y


x1=np.array([2,-1,3])
x2=np.array([1,2,-1,3])
W1=np.array([[0.5,1,-0.5],[1,-1,0.5],[-1,0.5,1]])
W2=np.array([[1,0.5,-1,2],[-1,1,0.5,-1]])
b1=np.array([0.2,-0.5,0.1])
b2=np.array([0.5,-0.5])

y1=layer(x1,W1,b1)
y2=layer(x2,W2,b2)
print("y1: ",y1)

assert np.allclose(y1, [0.0, 4.0, 0.6])
assert y1.shape == (3,)
assert y1.ndim == 1
print("TEST LAYER OK")

print("y2: ",y2)
assert np.allclose(y2, [9.5,0])
assert x2.shape == (4,)
assert W2.shape == (2,4)
assert y2.shape == (2,)
assert b2.shape == (2,)

print("TEST LAYER NON-SQUARE OK")