import numpy as np

class Embedding:
    def __init__(self, W):
        self.params = [W]
        self.grads = [np.zeros_like(W)]
        self.idx = None

    def forward(self, idx):
        W, = self.params
        self.idx = idx
        out = W[idx]
        return out

    def backward(self, dout):
        dW, = self.grads
        dW[...] = 0
        np.add.at(dW, self.idx, dout)
        return None
class TimeEmbedding:
    def __init__(self, W):
        self.params = [W]
        self.grads = [np.zeros_like(W)]
        self.layers = None

    def forward(self, xs):
        N, T = xs.shape
        V, D = self.params[0].shape
        self.layers = []
        out = np.empty((N, T, D), dtype='f')

        # 逐时间步前向
        for t in range(T):
            layer = Embedding(*self.params)
            x = xs[:, t]
            out[:, t, :] = layer.forward(x)
            self.layers.append(layer)
        return out

    def backward(self, dout):
        N, T, D = dout.shape
        dW = 0
        # 逆序反向传播
        for t in reversed(range(T)):
            layer = self.layers[t]
            layer.backward(dout[:, t, :])
            dW += layer.grads[0]
        self.grads[0][...] = dW
        return None