import numpy as np

def mse(y_pred,y_true):
    assert y_pred.shape == y_true.shape
    MSE=(np.sum((y_pred-y_true)**2))/(y_pred.size)
    return MSE



y_pred1=np.array([3,5,2,7])
y_true1=np.array([2,5,4,6])

y_pred2=np.array([1,2,3])
y_true2=np.array([1,2,3])

y_pred3=np.array([5,5,5])
y_true3=np.array([3,3,3])

y_pred4=np.array([2,-2])
y_true4=np.array([0,0])

MSE1=mse(y_pred1,y_true1)
MSE2=mse(y_pred2,y_true2)
MSE3=mse(y_pred3,y_true3)
MSE4=mse(y_pred4,y_true4)

print("MSE1: ",MSE1)
assert np.isclose(MSE1,1.5)
print("MSE2: ",MSE2)
assert np.isclose(MSE2,0)
print("MSE3: ",MSE3)
assert np.isclose(MSE3,4)
print("MSE4: ",MSE4)
assert np.isclose(MSE4,4)