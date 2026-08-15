"""
PyTorch 版 MNIST 神经网络 —— 与 mnist_nn.py 结构一一对应
对比学习：同样的网络，PyTorch 替你做了什么？
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ============================================================
# 1. 数据加载 —— PyTorch 内置 MNIST，一行搞定下载+预处理
# ============================================================

# NumPy 版要手写: 下载 .gz → 解析 IDX → 归一化 → 展平 → one-hot
# PyTorch 版:   torchvision 全包了
transform = transforms.Compose([
    transforms.ToTensor(),           # 自动归一化到 [0,1]，HWC→CHW
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST 标准均值/标准差
])

train_dataset = datasets.MNIST(
    root="./mnist_data", train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root="./mnist_data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=1000, shuffle=False)


# ============================================================
# 2. 模型定义 —— 不再手写 forward/backward/update
# ============================================================

class TorchNN(nn.Module):
    """与 NumPy 版完全相同的结构：784 -> 128 -> 64 -> 10"""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)   # 内置 W 和 b，自动 He 初始化
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

        # PyTorch 默认用 Kaiming Uniform（He 初始化的变体），效果类似
        # 不需要手动写 np.sqrt(2/in_features)

    def forward(self, x):
        # 只需要写前向传播！
        # backward() 和 update() 由 PyTorch 自动微分 + 优化器完成
        x = x.view(-1, 784)              # 展平 (N,1,28,28) → (N,784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)                  # 输出 logits，不接 softmax
        return x

        # 注意：CrossEntropyLoss 内部包含 softmax，所以这里不写


# ============================================================
# 3. 训练 & 评估 —— 不再手写 for i in range(n_batches)
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion):
    """训练一个 epoch"""
    model.train()
    total_loss, correct, total = 0, 0, 0

    for X, y in loader:                  # DataLoader 自动分批 + 打乱
        optimizer.zero_grad()            # 清空上一轮的梯度

        logits = model(X)                # 前向传播（只调 forward）
        loss = criterion(logits, y)      # 算损失

        loss.backward()                  # 自动反向传播！替代手写的 6 层 backward
        optimizer.step()                 # 自动更新参数！替代手写的 layer.update(lr)

        total_loss += loss.item() * X.size(0)
        _, pred = torch.max(logits, 1)   # argmax，等价于 np.argmax
        correct += (pred == y).sum().item()
        total += X.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    """测试集评估（不计算梯度）"""
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():                # 关闭自动微分，省内存+加速
        for X, y in loader:
            logits = model(X)
            loss = criterion(logits, y)
            total_loss += loss.item() * X.size(0)
            _, pred = torch.max(logits, 1)
            correct += (pred == y).sum().item()
            total += X.size(0)

    return total_loss / total, correct / total


# ============================================================
# 4. 主函数
# ============================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    model = TorchNN().to(device)

    # PyTorch 内置交叉熵 = softmax + NLLLoss，和 NumPy 版的 SoftmaxCrossEntropy 一样
    criterion = nn.CrossEntropyLoss()

    # SGD 优化器，和 NumPy 版一样
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    print("=" * 60)
    print("模型结构:")
    print("=" * 60)
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")

    print("\n" + "=" * 60)
    print("开始训练 (20 epochs)")
    print("=" * 60)

    for epoch in range(20):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, test_loader, criterion)

        print(f"Epoch {epoch+1:2d}/20  "
              f"| Train Loss: {train_loss:.4f}  "
              f"| Train Acc: {train_acc:.4f}  "
              f"| Test Acc: {test_acc:.4f}")

    print("\n" + "=" * 60)
    print("预测样例（前 10 张测试图）")
    print("=" * 60)
    model.eval()
    X_sample, y_sample = next(iter(test_loader))
    X_sample, y_sample = X_sample[:10].to(device), y_sample[:10]
    with torch.no_grad():
        logits = model(X_sample)
        preds = torch.argmax(logits, 1).cpu()
    for i in range(10):
        ok = "OK" if preds[i] == y_sample[i] else "WRONG"
        print(f"   真实: {y_sample[i].item()}, 预测: {preds[i].item()}  [{ok}]")


if __name__ == "__main__":
    main()
