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


def layer_batch(X,W,b):
    S=X @ W.T
    Z=S+b
    H=relu(Z)
    return H

def forward_batch(X,W1,b1,W2,b2):
    H_batch=layer_batch(X,W1,b1)
    Y_batch=layer_batch(H_batch,W2,b2)
    return Y_batch


X=np.array([[2,-1,3],[1,2,-1],[0,1,2],[-2,1,0]])
X1=X[0]
X2=X[1]
X3=X[2]
X4=X[3]
W1=np.array([[0.5,1,-0.5],[1,-1,0.5],[-1,0.5,1],[0.5,0.5,0.5]])

W2=np.array([[1,0.5,-1,2],[-1,-0.5,1,0.5]])


b1=np.array([0.2,-0.5,0.1,-1])
b2=np.array([0.5,-0.5])
S1= X @ W1.T
Z1=S1+b1
H=relu(Z1)
print("S1",S1)
print("Z1",Z1)
print("H",H)

assert X.shape == (4,3)
assert W1.shape == (4,3)
assert b1.shape == (4,)
assert H.shape == (4,4)
assert H.ndim == 2
assert np.allclose(H, [[0,4,0.6,1],[3.2,0,0,0],[0.2,0,2.6,0.5],[0.2,0,2.6,0]])
print ("TEST BATCH HIDDEN LAYER OK")

S2=H @ W2.T
Z2=S2+b2
Y=relu(Z2)
print("S2",S2)
print("Z2",Z2)
print("Y",Y)

assert W2.shape == (2,4)
assert b2.shape == (2,)
assert Y.shape == (4,2)
assert Y.ndim == 2
assert np.allclose(Y, [[3.9,0],[3.7,0],[0,2.15],[0,1.9]])
print ("TEST BATCH OUTPUT LAYER OK")

H_batch=layer_batch(X,W1,b1)

assert H_batch.shape == (4,4)
assert H_batch.ndim == 2
assert np.allclose(H_batch, H)
print("TEST LAYER BATCH FUNCTION OK")

Y_batch=forward_batch(X,W1,b1,W2,b2)

assert Y_batch.shape == (4,2)
assert Y_batch.ndim == 2
assert np.allclose(Y_batch, [[3.9,0],[3.7,0],[0,2.15],[0,1.9]])

Y1=forward(X1,W1,b1,W2,b2)
Y2=forward(X2,W1,b1,W2,b2)
Y3=forward(X3,W1,b1,W2,b2)
Y4=forward(X4,W1,b1,W2,b2)
Y_individual=np.array([Y1,Y2,Y3,Y4])
print("Y_individual",Y_individual)
assert Y_individual.shape == (4,2)
assert Y_individual.ndim == 2
assert np.allclose(Y_individual, Y_batch)

print("TEST BATCH VS INDIVIDUAL OK")