import numpy as np

a = [1, 2, 3]
b = np.array([1, 2, 3])

print(type(a))
print(type(b))

print(b.shape)
print(b.ndim)
print(b.dtype)
print(b.size)
print(a * 2)
print(b * 2)
print(a + a)
print(b + b)
c = np.array([4, 5, 6])
print(b * c)
print(np.dot(b, c))
print(b @ c)
assert np.dot(b, c) == 32
assert b @ c == 32, "Prodotto scalare errato"
assert np.array_equal(b * c, [4, 10, 18])
print("TEST OK")