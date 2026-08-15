import numpy as np
class SoftmaxWithLoss:
    def __init__(self):
        # 保存中间变量，反向传播要用
        self.params = []  # 本层无训练权重，空列表
        self.grads = []   # 无梯度
        self.y = None     # softmax输出概率
        self.t = None     # 真实标签target（单词id）

    def softmax(self, x):
        # 防止指数爆炸，每行减去该行最大值
        if x.ndim == 2:
            x = x - np.max(x, axis=1, keepdims=True)
            exp_x = np.exp(x)
            return exp_x / np.sum(exp_x, axis=1, keepdims=True)
        # 一维向量情况
        x = x - np.max(x)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x)

    def cross_entropy_error(self, y, t):
        batch_size = y.shape[0]
        # t是数字索引（目标词id），直接取出对应概率
        return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size

    # 前向传播：输入得分score、真实目标t，返回loss损失
    def forward(self, score, t):
        self.t = t
        self.y = self.softmax(score)
        loss = self.cross_entropy_error(self.y, t)
        return loss

    # 反向传播：传回损失对score的梯度dscore
    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        # 复制概率
        dscore = self.y.copy()
        # 真实标签位置 -1
        dscore[np.arange(batch_size), self.t] -= 1
        # 除以批次数量归一化
        dscore = dscore / batch_size
        # dout是上游梯度，链式相乘
        dscore = dscore * dout
        return dscore