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
    weight_updated=w-lr*grad
    return weight_updated


def train(x, y_true, w, lr, n_iterations):
    weight_history = []
    prediction_history = []
    loss_history = []
    gradient_history = []
    for i in range(n_iterations+1) :
        y_pred=predict(x,w)
        loss=mse(y_pred,y_true)
        grad=gradient(x,y_true,w)
        weight_history.append(w)
        prediction_history.append(y_pred)
        loss_history.append(loss)
        gradient_history.append(grad)
        if (i<n_iterations):
            w=update_weight(w,grad,lr)

    return weight_history,prediction_history,loss_history,gradient_history


x = np.array([2.0])
w = 1.0
y_true=np.array([6.0])
lr=0.1
n_iterations=10
learning_rates = [0.01, 0.1, 0.125, 0.2, 0.25, 0.3]
for n in range(len(learning_rates)):
    weight_history,prediction_history,loss_history,gradient_history=train(x, y_true, w, learning_rates[n], n_iterations)
    print("Learning_rate",learning_rates[n])
    print("Weight_history: ",weight_history)
    print("Loss_initial & final", loss_history[0],loss_history[-1])
    if (learning_rates[n] == 0.125):
        assert (np.isclose(loss_history[1], 0))
    if (learning_rates[n] == 0.2):
        assert(loss_history[-1] < loss_history[0])
    if (learning_rates[n] == 0.25):
        assert np.isclose(loss_history[-1], loss_history[0])
    if (learning_rates[n] == 0.3):
        assert(loss_history[-1] > loss_history[0])





weight_history,prediction_history,loss_history,gradient_history=train(x, y_true, w, lr, n_iterations)



print("Weight_history: ", weight_history)
print("\n")
print("Prediction_history: ",prediction_history)
print("\n")
print("Loss_history: ",loss_history)
print("\n")
print("Gradient_history: ",gradient_history)

assert len(weight_history) == 11
assert len(prediction_history) == 11
assert len(loss_history) == 11
assert len(gradient_history) == 11
assert np.isclose(weight_history[0], 1.0)
assert np.isclose(weight_history[-1], 2.9999997952, rtol=0, atol=1e-10)
assert np.isclose(loss_history[0], 16)
assert np.isclose(loss_history[-1], 1.6777216e-13, rtol=1e-6, atol=0)

print("ALL GRADIENT DESCENT TESTS PASSED")