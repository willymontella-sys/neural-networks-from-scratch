import numpy as np

A = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print(A)
print(A.shape)
print(A.ndim)
print(A.dtype)
print(A.size)
print(A[0, 0])
print(A[1, 2])
print(A[0, :])
print(A[:, 1])
print(A.T)
print(A.T.shape)
print(A.T.ndim)
B = A.T

assert B.shape == (3, 2)
assert B.ndim == 2
assert B.size == 6

print(np.shares_memory(A, B))

print("TEST OK")
B[0, 1] = 99

print("A:")
print(A)

print("B:")
print(B)
C = A.T.copy()

C[0, 1] = 77

print("A:")
print(A)

print("C:")
print(C)

print(np.shares_memory(A, C))
assert C[0, 1] == 77
assert A[1, 0] == 99
assert np.shares_memory(A, B)
assert not np.shares_memory(A, C)

print("TEST VIEW/COPY OK")
print("Itemsize:", A.itemsize)
print("A strides:", A.strides)
print("B strides:", B.strides)
print("A nbytes:", A.nbytes)
assert A.itemsize == 8
assert A.strides == (24, 8)
assert B.strides == (8, 24)
assert A.nbytes == 48

print("TEST STRIDES OK")
M = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

x = np.array([1, 2, 3])

y = M @ x

print("y:", y)
print("y.shape:", y.shape)
assert np.array_equal(y, [14, 32])
assert y.shape == (2,)
assert y.ndim == 1

print("TEST MATRIX-VECTOR OK")
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4]
])

Y = M @ X

print("Y:", Y)
print("Y.shape:", Y.shape)
print("Y.ndim:", Y.ndim)

assert np.array_equal(Y, [[14, 20], [32, 47]])
assert Y.shape == (2, 2)
assert Y.ndim == 2

print("TEST MATRIX-MATRIX OK")