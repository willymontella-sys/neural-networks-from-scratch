import numpy as np

def relu_derivative(z):
    der_ReLU_z = z > 0
    der_ReLU_z=der_ReLU_z.astype(float)
    return der_ReLU_z

def forward(x, W, b):
    z=W @ x +b
    a = np.maximum(z, 0)
    return z,a

def mse(a, y):
    assert a.shape == y.shape
    loss=np.mean((a-y)**2)
    return loss

def backward(x, z, a, y,W):
    dL_da=(2*(a-y))/a.size
    delta=dL_da*relu_derivative(z)
    dL_dW=np.outer(delta, x)
    dL_db = delta
    dL_dx=W.T @ delta
    return dL_da,delta,dL_dW,dL_db,dL_dx

def compute_loss(x, W, b, y):
    z,a=forward(x,W,b)
    loss=mse(a,y)
    return loss


def numerical_gradient_b(x, W, b, y, epsilon):
    b_num_der=np.zeros_like(b)
    n = b.shape[0]
    for i in range(n):
        b_plus=b.copy()
        b_minus=b.copy()
        b_plus[i]=b[i]+epsilon
        b_minus[i]=b[i]-epsilon
        loss_plus=compute_loss(x,W,b_plus,y)
        loss_minus=compute_loss(x,W,b_minus,y)
        b_num_der[i]=(loss_plus-loss_minus)/(2*epsilon)
    return b_num_der

def numerical_gradient_x(x, W, b, y, epsilon):
    x_num_der=np.zeros_like(x)
    n = x.shape[0]
    for i in range(n):
        x_plus=x.copy()
        x_minus=x.copy()
        x_plus[i]=x[i]+epsilon
        x_minus[i]=x[i]-epsilon
        loss_plus=compute_loss(x_plus,W,b,y)
        loss_minus=compute_loss(x_minus,W,b,y)
        x_num_der[i]=(loss_plus-loss_minus)/(2*epsilon)
    return x_num_der


def numerical_gradient_W(x, W, b, y, epsilon):
    W_num_der=np.zeros_like(W)
    rows, cols = W.shape
    for i in range(rows) :
        for j in range(cols) :
            W_plus = W.copy()
            W_minus = W.copy()
            W_plus[i,j]=W[i,j]+epsilon
            W_minus[i,j]=W[i,j]-epsilon
            loss_plus=compute_loss(x,W_plus,b,y)
            loss_minus=compute_loss(x,W_minus,b,y)
            W_num_der[i,j]=(loss_plus-loss_minus)/(2*epsilon)

    return W_num_der


#ReLU Derivation
z = np.array([-3.0, -0.5, 0.0, 1.0, 4.0])

der_ReLU_z=relu_derivative(z)
print("dRelu()/dz: ", der_ReLU_z)
assert np.allclose(der_ReLU_z,[0., 0., 0., 1., 1.])
assert der_ReLU_z.shape == (5,)
assert der_ReLU_z.dtype == np.float64
print("TEST RELU DERIVATIVE OK")

#Prediction
x=np.array([2.0,-1.0,3.0])
W=np.array([[1,0.5,-0.5],[-1,1,0.5]])
b=np.array([1,0.5])

z,a=forward(x,W,b)
print("z: ",z)
print("a: ",a)
assert np.allclose(z,[1,-1])
assert np.allclose(a,[1,0])
assert z.shape == (2,)
assert a.shape == (2,)
print("TEST FORWARD OK")

y=np.array([3,2])
loss=mse(a,y)
print ("Loss: ",loss)
assert np.isclose(loss,4)
assert loss.shape==()
print("TEST MSE OK")

#Derivation of Loss dL/da

dL_da,delta,dL_dW,dL_db,dL_dx=backward(x,z,a,y,W)
print("dL_da: ",dL_da)
assert np.allclose(dL_da,[-2,-2])
assert dL_da.shape == (2,)
#Assert delta
print("delta: ",delta)
assert np.allclose(delta,[-2,0])
assert delta.shape == (2,)
print("TEST DELTA OK")
print("dL/dW: ",dL_dW)
assert np.allclose(dL_dW,[[-4,2,-6],[0,0,0]])
assert dL_dW.shape == (2,3)
print("dL/db: ",dL_db)
assert np.allclose(dL_db,[-2,0])
assert dL_db.shape == b.shape
print("dL/dx: ",dL_dx)
assert np.allclose(dL_dx,[-2,-1,1])
assert dL_dx.shape == x.shape

print("TEST ANALYTICAL GRADIENTS OK")

loss=compute_loss(x,W,b,y)
assert np.isclose(loss,4)
print("TEST COMPUTE LOSS OK")

epsilon = 1e-5
num_der_loss=numerical_gradient_W(x, W, b, y, epsilon)
print("Num_der_loss: ",num_der_loss)
assert np.allclose(num_der_loss,[[-4,2,-6],[0,0,0]])
assert num_der_loss.shape == W.shape
assert np.allclose(num_der_loss,dL_dW,rtol=0,atol=1e-8)

num_der_loss_b=numerical_gradient_b(x, W, b, y, epsilon)
print("Num_der_loss_b: ",num_der_loss_b)
assert np.allclose(num_der_loss_b,[-2,0])
assert num_der_loss_b.shape == b.shape
assert np.allclose(num_der_loss_b,dL_db,rtol=0,atol=1e-8)

num_der_loss_x=numerical_gradient_x(x, W, b, y, epsilon)
print("Num_der_loss_x: ",num_der_loss_x)
assert np.allclose(num_der_loss_x,[-2,-1,1])
assert num_der_loss_x.shape == x.shape
assert np.allclose(num_der_loss_x,dL_dx,rtol=0,atol=1e-8)

print("ALL GRADIENT CHECKING TESTS PASSED")
