"""
纯 NumPy 手写神经网络 —— MNIST 手写数字识别
每个层独立编写:Linear、ReLU、SoftmaxCrossEntropy、SGD
"""

import numpy as np
import gzip
import os
import urllib.request

# ============================================================
# 1. MNIST 数据集下载与加载
# ============================================================
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}


def download_mnist(data_dir: str):
    """下载 MNIST 数据集到指定目录（如果尚未下载）"""
    os.makedirs(data_dir, exist_ok=True)
    for name, filename in FILES.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            print(f"下载 {filename} ...")
            urllib.request.urlretrieve(MNIST_URL + filename, path)
            print(f"  -> {path} 完成")
        else:
            print(f"已存在: {filename}")


def _read_idx_images(path: str) -> np.ndarray:
    """读取 IDX 格式的图像文件"""
    with gzip.open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        n_images = int.from_bytes(f.read(4), "big")
        n_rows = int.from_bytes(f.read(4), "big")
        n_cols = int.from_bytes(f.read(4), "big")
        buf = f.read(n_images * n_rows * n_cols)
        data = np.frombuffer(buf, dtype=np.uint8).reshape(n_images, n_rows, n_cols)
    return data


def _read_idx_labels(path: str) -> np.ndarray:
    """读取 IDX 格式的标签文件"""
    with gzip.open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        n_labels = int.from_bytes(f.read(4), "big")
        buf = f.read(n_labels)
        data = np.frombuffer(buf, dtype=np.uint8)
    return data


def load_mnist(data_dir: str):
    """加载 MNIST 数据集，返回 (X_train, y_train, X_test, y_test)"""
    X_train = _read_idx_images(os.path.join(data_dir, FILES["train_images"]))
    y_train = _read_idx_labels(os.path.join(data_dir, FILES["train_labels"]))
    X_test  = _read_idx_images(os.path.join(data_dir, FILES["test_images"]))
    y_test  = _read_idx_labels(os.path.join(data_dir, FILES["test_labels"]))

    # 归一化像素值到 [0, 1]
    X_train = X_train.astype(np.float32) / 255.0
    X_test  = X_test.astype(np.float32) / 255.0

    # 展平为 (N, 784)
    X_train = X_train.reshape(-1, 784)
    X_test  = X_test.reshape(-1, 784)

    # 标签转为 one-hot
    y_train_oh = np.eye(10)[y_train]
    y_test_oh  = np.eye(10)[y_test]

    return X_train, y_train, y_train_oh, X_test, y_test, y_test_oh


# ============================================================
# 2. 各层实现（每个层有 forward 和 backward）
# ============================================================

class Linear:
    """全连接层: out = x @ W + b"""

    def __init__(self, in_features: int, out_features: int):
        # He 初始化
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros((1, out_features))
        # 缓存 forward 的中间值，backward 时使用
        self.x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x                      # 存下输入，backward 用
        return x @ self.W + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # dout: 上游梯度，shape (N, out_features)
        self.dW = self.x.T @ dout       # (in, out)
        self.db = dout.sum(axis=0, keepdims=True)  # (1, out)
        return dout @ self.W.T          # 传给下一层的梯度

    def update(self, lr: float):
        self.W -= lr * self.dW
        self.b -= lr * self.db


class ReLU:
    """ReLU 激活: out = max(0, x)"""

    def __init__(self):
        self.mask = None  # 记录哪些位置 x > 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mask = (x > 0)
        return x * self.mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.mask


class SoftmaxCrossEntropy:
    """Softmax + 交叉熵损失（合并计算，数值更稳定）"""

    def __init__(self):
        self.y_true = None   # one-hot 真实标签
        self.probs = None    # softmax 概率
        self.loss = None

    def forward(self, logits: np.ndarray, y_true: np.ndarray) -> float:
        """
        logits: (N, 10)  未经 softmax 的输出
        y_true: (N, 10)  one-hot 标签
        返回标量损失值
        """
        self.y_true = y_true
        N = logits.shape[0]

        # 数值稳定：减去每行最大值
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        self.probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)

        # 交叉熵: -1/N * Σ y_true * log(probs)
        eps = 1e-12
        self.loss = -np.sum(y_true * np.log(self.probs + eps)) / N
        return self.loss

    def backward(self) -> np.ndarray:
        """返回对 logits 的梯度: (probs - y_true) / N"""
        N = self.y_true.shape[0]
        return (self.probs - self.y_true) / N


# ============================================================
# 3. 神经网络模型（组合各层）
# ============================================================

class NeuralNetwork:
    """三层 MLP:784 -> 128 -> 64 -> 10"""

    def __init__(self):
        self.fc1 = Linear(784, 128)
        self.relu1 = ReLU()
        self.fc2 = Linear(128, 64)
        self.relu2 = ReLU()
        self.fc3 = Linear(64, 10)
        self.loss_fn = SoftmaxCrossEntropy()

        # 把所有含参数的可训练层集中起来
        self.trainable = [self.fc1, self.fc2, self.fc3]

    def forward(self, x: np.ndarray, y_true: np.ndarray) -> float:
        """前向传播，返回损失"""
        out = self.fc1.forward(x)
        out = self.relu1.forward(out)
        out = self.fc2.forward(out)
        out = self.relu2.forward(out)
        out = self.fc3.forward(out)
        loss = self.loss_fn.forward(out, y_true)
        return loss

    def backward(self):
        """反向传播"""
        grad = self.loss_fn.backward()       # ∂L/∂logits
        grad = self.fc3.backward(grad)
        grad = self.relu2.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.fc1.backward(grad)

    def update(self, lr: float):
        """SGD 参数更新"""
        for layer in self.trainable:
            layer.update(lr)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """推理：返回预测类别 (N,)"""
        out = self.fc1.forward(x)
        out = self.relu1.forward(out)
        out = self.fc2.forward(out)
        out = self.relu2.forward(out)
        out = self.fc3.forward(out)
        return np.argmax(out, axis=1)


# ============================================================
# 4. 训练循环
# ============================================================

def accuracy(y_pred: np.ndarray, y_true_label: np.ndarray) -> float:
    return np.mean(y_pred == y_true_label)


def train(model: NeuralNetwork, X_train, y_train_oh, y_train_label,
          X_test, y_test_oh, y_test_label,
          epochs: int = 20, batch_size: int = 64, lr: float = 0.01):
    """完整的训练循环"""
    n_samples = X_train.shape[0]
    n_batches = n_samples // batch_size

    for epoch in range(epochs):
        # 每个 epoch 打乱数据
        perm = np.random.permutation(n_samples)
        X_shuf = X_train[perm]
        y_shuf_oh = y_train_oh[perm]

        total_loss = 0.0

        for i in range(n_batches):
            start = i * batch_size
            end = start + batch_size
            X_batch = X_shuf[start:end]
            y_batch = y_shuf_oh[start:end]

            # 前向
            loss = model.forward(X_batch, y_batch)
            total_loss += loss

            # 反向
            model.backward()

            # 更新参数
            model.update(lr)

        avg_loss = total_loss / n_batches

        # 每个 epoch 结束后评估
        train_pred = model.predict(X_train)
        test_pred  = model.predict(X_test)
        train_acc = accuracy(train_pred, y_train_label)
        test_acc  = accuracy(test_pred, y_test_label)

        print(f"Epoch {epoch+1:2d}/{epochs}  "
              f"| Loss: {avg_loss:.4f}  "
              f"| Train Acc: {train_acc:.4f}  "
              f"| Test Acc: {test_acc:.4f}")

    return model


# ============================================================
# 5. 主函数
# ============================================================

def main():
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_data")

    print("=" * 60)
    print("1. 下载 MNIST 数据集")
    print("=" * 60)
    download_mnist(data_dir)

    print("\n" + "=" * 60)
    print("2. 加载数据")
    print("=" * 60)
    X_train, y_train_label, y_train_oh, X_test, y_test_label, y_test_oh = load_mnist(data_dir)
    print(f"   训练集: {X_train.shape[0]} 张, 测试集: {X_test.shape[0]} 张")
    print(f"   输入维度: {X_train.shape[1]} (28×28 展平)")

    print("\n" + "=" * 60)
    print("3. 创建神经网络（每层独立编写）")
    print("=" * 60)
    model = NeuralNetwork()
    print("   fc1     : Linear  (784 -> 128)  — 参数: 784×128 + 128 = 100,480")
    print("   relu1   : ReLU    (128)          — 参数: 0")
    print("   fc2     : Linear  (128 -> 64)    — 参数: 128×64 + 64 = 8,256")
    print("   relu2   : ReLU    (64)           — 参数: 0")
    print("   fc3     : Linear  (64 -> 10)     — 参数: 64×10 + 10 = 650")
    print("   loss    : SoftmaxCrossEntropy    — 参数: 0")
    print(f"   总参数量: {sum(l.W.size + l.b.size for l in model.trainable):,}")

    print("\n" + "=" * 60)
    print("4. 开始训练")
    print("=" * 60)
    train(model, X_train, y_train_oh, y_train_label,
          X_test, y_test_oh, y_test_label,
          epochs=20, batch_size=64, lr=0.01)

    print("\n" + "=" * 60)
    print("5. 最终评估")
    print("=" * 60)
    test_pred = model.predict(X_test)
    final_acc = accuracy(test_pred, y_test_label)
    print(f"   测试集准确率: {final_acc:.4f} ({final_acc*100:.2f}%)")

    # 显示几个预测样例
    print("\n" + "=" * 60)
    print("6. 预测样例（前 10 张测试图）")
    print("=" * 60)
    samples = model.predict(X_test[:10])
    for i in range(10):
        ok = "OK" if samples[i] == y_test_label[i] else "WRONG"
        print(f"   真实: {y_test_label[i]}, 预测: {samples[i]}  [{ok}]")


if __name__ == "__main__":
    main()
