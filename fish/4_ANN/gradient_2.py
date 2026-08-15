import sys,os
sys.path.append(r"E:\python")
import numpy as np
from fish.Network.Network_softmax import softmax
from fish.ANN.error import cross_entropy_error
from fish.ANN.gradient import numerical_gradient
class simpleNet:
    def __init__(self):
        self.W=np.random.randn(2,3)
    def predict(self,x):
        return np.dot(x,self.W)
    def loss(self,x,t):
        z=self.oredict(x)
        y=softmax(z)
        loss=cross_entropy_error(y,t)

        return loss
net=simpleNet()
print(net.W)