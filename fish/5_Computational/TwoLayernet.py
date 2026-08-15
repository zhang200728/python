import sys,os
sys.path.append(r"E:\python")
import numpy as np 
from collections import OrderedDict
from fish.ANN.gradient import numerical_gradient

class TwoLayerNet:
    def __init__(self,input_size,hidden_size,output_size,
                 weight_init_std=0.01):
        self.params={}
        self.params['W1']=weight_init_std*\
                            np.random.randn(input_size,hidden_size)
        self.params['b1']=np.zeros(hidden_size)
        self.params['W2']=weight_init_std*\
                            np.random.randn(hidden_size,output_size)
        self.params['b2']=np.zeros(output_size)
    def predict(self,x):
        for layer in self.layers.values():
            x=layer.forward(x)
        return x