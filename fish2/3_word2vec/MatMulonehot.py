import sys
sys.path.append('..')
import numpy as np
class MatMul:
    def __init__(self,W):
        self.params=[W]
        self.grads=[np.zeros_like(W)]
        self.x=None
    def forward(self,x):
        W,=self.params
        out=np.dot(x,W)
        self.x=x
        return out
    def backward(self,dout):
        W,=self.params
        dx=np.dot(dout,W.T)
        dW=np.dot(self.x.T,dout)
        self.grads[0][...]=dW
        return dx
c = np.array([[1, 0, 0, 0, 0, 0, 0]])
W = np.random.randn(7, 3)
layer = MatMul(W)
h = layer.forward(c)
print(h)