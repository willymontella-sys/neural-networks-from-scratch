import numpy as np

def relu(x):
    risultato=np.maximum(x,0)
    return risultato

x = np.array([-3,-1,0,2,5])
y=relu(x)
print("y:", y)
assert np.array_equal(y, [0,0,0,2,5])
assert y.shape == (5,)
assert y.ndim == 1
assert not np.shares_memory(x, y)

print("TEST RELU VECTOR OK")

A = np.array([
    [-3, 2, -1],
    [4, -5, 0]
])

B=relu(A)
print("B:", B)
assert np.array_equal(B,[[0,2,0],[4,0,0]])
assert B.shape == (2,3)
assert B.ndim == 2
assert not np.shares_memory(A, B)
print("TEST RELU MATRIX OK")