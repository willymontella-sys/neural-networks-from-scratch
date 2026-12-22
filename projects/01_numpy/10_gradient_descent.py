import numpy as np

def predict(x,w):
    y_pred=x * w
    return y_pred

def mse(y_pred,y_true):
    assert y_pred.shape == y_true.shape
    loss=np.mean((y_pred-y_true)**2)
    return loss


def gradient(x,y,w):
    gradient=np.mean(2*w*x**2-2*x*y)
    return gradient


def update_weight(w,grad,lr):
    weigth_updated=w-lr*grad
    return weigth_updated




x = np.array([2.0])
w = 1.0
y_true=np.array([6.0])
lr=0.1

y_pred=predict(x,w)
print("y_pred",y_pred)
assert np.isclose(y_pred,[2,])
loss_initial=mse(y_pred,y_true)
print("Loss_initial",loss_initial)
assert np.isclose(loss_initial,16)

grad=gradient(x,y_true,w)
print("Grad",grad)
assert np.isclose(grad,-16)

weigth_updated=update_weight(w,grad,lr)
print("Weigth_updated",weigth_updated)
assert np.isclose(weigth_updated,2.6)
y_pred_new=predict(x,weigth_updated)
print("y_pred_new:",y_pred_new)
assert np.allclose(y_pred_new,5.2)

loss_new=mse(y_pred_new,y_true)
print("Loss_new:",loss_new)
assert np.isclose(loss_new,0.64)
assert (loss_initial > loss_new)
