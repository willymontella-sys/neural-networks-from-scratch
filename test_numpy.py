import sys
import numpy as np

print("Python:", sys.executable)
print("NumPy:", np.__version__)

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print("a =", a)
print("b =", b)
print("Somma:", a + b)
print("Prodotto scalare:", np.dot(a, b))

assert np.dot(a, b) == 32

print("TEST OK")