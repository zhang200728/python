import numpy as np
class Affine:
    def __init__(self, W, b):
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)]
        self.x = None

    def forward(self, x):
        W, b = self.params
        out = np.dot(x, W) + b
        self.x = x
        return out

    def backward(self, dout):
        W, b = self.params
        dx = np.dot(dout, W.T)
        dW = np.dot(self.x.T, dout)
        db = np.sum(dout, axis=0)
        self.grads[0][...] = dW
        self.grads[1][...] = db
        return dx
class TimeAffine:
    def __init__(self, W, b):
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)]
        self.x = None

    def forward(self, x):
        N, T, D_in = x.shape
        W, b = self.params
        D_out = W.shape[1]
        # 合并批次与时间维度，整体矩阵运算加速
        x_reshaped = x.reshape(N * T, D_in)
        out = np.dot(x_reshaped, W) + b
        self.x = x
        return out.reshape(N, T, D_out)

    def backward(self, dout):
        N, T, D_out = dout.shape
        W, b = self.params
        D_in = W.shape[0]
        dout_reshaped = dout.reshape(N * T, D_out)
        # 梯度计算
        dx = np.dot(dout_reshaped, W.T)
        dx = dx.reshape(N, T, D_in)
        dW = np.dot(self.x.reshape(N*T, D_in).T, dout_reshaped)
        db = np.sum(dout_reshaped, axis=0)
        self.grads[0][...] = dW
        self.grads[1][...] = db
        return dx