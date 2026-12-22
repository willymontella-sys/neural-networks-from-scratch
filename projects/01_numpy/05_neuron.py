import numpy as np

def relu(x):
    risultato=np.maximum(x,0)
    return risultato

def neuron(x,w,b):
   s=x @ w
   z=s+b
   y=relu(z)
   return  y

x1=np.array([2,-1,3])
w=np.array([0.5,1,-0.5])
b=0.2
y1=neuron(x1,w,b)
x2=np.array([4,2,1])

y2=neuron(x2,w,b)
print("y1: ",y1)
print("y2: ",y2)
assert np.isclose(y1,0 )
assert np.isclose(y2, 3.7)
print("TEST NEURON FUNCTION OK")