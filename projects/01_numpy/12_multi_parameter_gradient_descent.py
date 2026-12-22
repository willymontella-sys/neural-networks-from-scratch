import numpy as np

def predict(x, w, b):
    y=w*x+b
    return y

def mse(y_pred,y_true):
    assert y_pred.shape == y_true.shape
    loss=np.mean((y_pred-y_true)**2)
    return loss

def gradient(x, y, w, b):
    y_pred=predict(x,w,b)
    e=y_pred-y
    dL_dw=2*np.mean(x * e)
    dL_db=2*np.mean(e)
    grad_L=np.array([dL_dw,dL_db])
    return grad_L

def update_parameters(w, b, grad_L, lr):
    w_new=w-lr*grad_L[0]
    b_new=b-lr*grad_L[1]
    return w_new,b_new

def train(x, y_true, w, b, lr, n_iterations):
    weight_history = []
    bias_history = []
    prediction_history = []
    loss_history = []
    gradient_history = []
    for i in range(n_iterations+1) :
        y_pred=predict(x,w,b)
        loss=mse(y_pred,y_true)
        grad=gradient(x,y_true,w,b)
        weight_history.append(w)
        bias_history.append(b)
        prediction_history.append(y_pred)
        loss_history.append(loss)
        gradient_history.append(grad)
        if (i<n_iterations):
            w,b=update_parameters(w,b,grad,lr)
    return weight_history,bias_history,prediction_history,loss_history,gradient_history






x = np.array([0.0, 1.0, 2.0, 3.0])
y_true = np.array([1.0, 3.0, 5.0, 7.0])

w=0
b=0
lr=0.1
n_iterations=200
y_pred=predict(x,w,b)
assert np.allclose(y_pred,[0,0,0,0])
loss=mse(y_pred,y_true)
assert np.isclose(loss, 21)
grad_L=gradient(x,y_true,w,b)
assert np.shape (grad_L) == (2,)
print("grad_L",grad_L)
assert np.allclose(grad_L,[-17, -8])
w_new,b_new=update_parameters(w,b,grad_L,lr)
print("w_new",w_new)
assert np.isclose(w_new,1.7)
print("b_new",b_new)
assert np.isclose(b_new,0.8)
y_pred=predict(x,w_new,b_new)
print("y_pred",y_pred)
assert np.allclose(y_pred,[0.8, 2.5, 4.2, 5.9])
loss=mse(y_pred,y_true)
print("loss: ",loss)
assert np.isclose(loss, 0.535)
weight_history, bias_history, prediction_history, loss_history, gradient_history = train(x, y_true, w, b, lr, n_iterations)

print("Initial Weight: ",weight_history[0])
print("Final Weight: ",weight_history[-1])
print("Initial bias: ",bias_history[0])
print("Final bias: ",bias_history[-1])
print("Initial loss: ",loss_history[0])
print("Final_loss: ",loss_history[-1])
print("Final prediction: ",prediction_history[-1])
print("Final gradient: ",gradient_history[-1])

assert len(weight_history) == 201
assert len(bias_history) == 201
assert len(prediction_history) == 201
assert len(loss_history) == 201
assert len(gradient_history) == 201
assert np.isclose(weight_history[0],0)
assert np.isclose(bias_history[0],0)
assert np.isclose(loss_history[0],21)
assert np.isclose(weight_history[-1],2,rtol=0, atol=1e-6)
assert np.isclose(bias_history[-1],1,rtol=0, atol=1e-6)
assert loss_history[-1] < 1e-12
assert np.allclose(prediction_history[-1],[1, 3, 5, 7],rtol=0, atol=1e-6)
assert np.allclose(gradient_history[-1],[0,0],rtol=0, atol=1e-6)
assert loss_history[0]>loss_history[-1]
print("ALL MULTI-PARAMETER GRADIENT DESCENT TESTS PASSED")









w=2
b=1
y_pred=predict(x,w,b)
assert np.allclose(y_pred,[1, 3, 5, 7])
loss=mse(y_pred,y_true)
assert np.isclose(loss,0)

grad_L=gradient(x,y_true,w,b)
print("grad_L",grad_L)
assert np.allclose(grad_L,[0, 0])
assert np.shape (grad_L) == (2,)



w=1.7
b=0.8
y_pred=predict(x,w,b)
assert np.allclose(y_pred,[0.8, 2.5, 4.2, 5.9])
loss=mse(y_pred,y_true)
assert np.isclose(loss, 0.535)


print("ALL GRADIENT TESTS PASSED")
