import numpy as np

# 手动实现需要的工具函数，不用依赖common文件夹
def softmax(x):
    if x.ndim == 2:
        x = x.T
        x = x - np.max(x, axis=0)
        y = np.exp(x) / np.sum(np.exp(x), axis=0)
        return y.T
    x = x - np.max(x)
    return np.exp(x) / np.sum(np.exp(x))

def cross_entropy_error(y, t):
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)
    if t.size == y.size:
        t = t.argmax(axis=1)
    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size

def numerical_gradient(f, x):
    h = 1e-4
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        tmp_val = x[idx]
        x[idx] = tmp_val + h
        fxh1 = f(x)
        x[idx] = tmp_val - h
        fxh2 = f(x)
        grad[idx] = (fxh1 - fxh2) / (2*h)
        x[idx] = tmp_val
    return grad

# 完整的simpleNet类
class simpleNet:
    def __init__(self):
        # 用高斯分布初始化2×3的权重矩阵
        self.W = np.random.randn(2, 3)
    
    def predict(self, x):
        # 前向传播：矩阵乘法
        return np.dot(x, self.W)
    
    def loss(self, x, t):
        # 计算损失
        z = self.predict(x)
        y = softmax(z)
        loss = cross_entropy_error(y, t)
        return loss

# 测试代码
if __name__ == '__main__':
    net = simpleNet()
    print("初始权重W的形状：", net.W.shape)
    print("初始权重W：\n", net.W)

    # 输入数据（2维）
    x = np.array([0.6, 0.9])
    # 正确标签（one-hot形式，3维）
    t = np.array([0, 0, 1])

    # 定义损失函数，用于求梯度
    f = lambda w: net.loss(x, t)
    # 计算W的梯度
    dW = numerical_gradient(f, net.W)

    print("\n权重W的梯度dW：\n", dW)