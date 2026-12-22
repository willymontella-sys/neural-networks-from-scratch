import numpy as np

A = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

B = A + 10

print("A:", A)
print("B:", B)
print("B.shape:", B.shape)
print("B.ndim:", B.ndim)
print("Shared memory:", np.shares_memory(A, B))

assert np.array_equal(B, [[11, 12, 13], [14, 15, 16]])
assert B.shape == (2, 3)
assert B.ndim == 2
assert not np.shares_memory(A, B)

print("TEST SCALAR BROADCASTING OK")
v = np.array([10, 20, 30])

C = A + v

print("C:", C)
assert np.array_equal(C, [[11, 22, 33], [14, 25, 36]])
assert C.shape == (2, 3)
assert C.ndim == 2
assert not np.shares_memory(A, C)

print("TEST VECTOR BROADCASTING OK")
w = np.array([[100], [200]])
D=A+w
print("D:", D)
assert w.shape == (2, 1)
assert np.array_equal(D, [[101, 102, 103], [204, 205, 206]])
assert D.shape == (2, 3)
assert D.ndim == 2
assert not np.shares_memory(A, D)
print("TEST COLUMN BROADCASTING OK")
E = np.array([
    [[1, 1, 1, 1]],
    [[1, 1, 1, 1]],
    [[1, 1, 1, 1]],
    [[1, 1, 1, 1]],
    [[1, 1, 1, 1]]
])
F = np.array([
    [[1, 1, 1, 1],
    [1, 1, 1, 1],
    [1, 1, 1, 1]],
])
G=E+F
print("G :",G)
print("G shape:",G.shape)
assert G.shape == (5, 3,4)
assert G.ndim ==3
assert np.array_equal(G, [[[2,2,2,2] , [2,2,2,2] , [2,2,2,2]] ,
                          [[2,2,2,2] , [2,2,2,2] , [2,2,2,2]] ,
                          [[2,2,2,2] , [2,2,2,2] , [2,2,2,2]] ,
                          [[2,2,2,2] , [2,2,2,2] , [2,2,2,2]] ,
                          [[2,2,2,2] , [2,2,2,2] , [2,2,2,2]]])

assert np.all(G == 2)

print("TEST 3D BROADCASTING OK")