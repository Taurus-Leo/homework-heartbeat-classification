"""
main.py - 心跳信号分类原始版本
所有输出文件保存到 outputs/ 文件夹
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import warnings
warnings.filterwarnings('ignore')

# ==================== 创建输出文件夹（原始版本）====================
OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"输出文件夹: {OUTPUT_DIR}/")
print("="*60)

# ==================== 修复中文显示问题 ====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ==================== 模型定义 ====================
class HeartbeatCNN(nn.Module):
    """1D-CNN 心跳信号分类模型"""
    def __init__(self, input_dim, num_classes=4):
        super(HeartbeatCNN, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        self.pool = nn.MaxPool1d(kernel_size=2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.flatten_dim = 128 * (input_dim // 8)
        self.fc1 = nn.Linear(self.flatten_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ==================== 1. 数据加载和探索 ====================
print("\n【1. 加载数据】")
df = pd.read_csv('data/train.csv')
print(f"原始数据形状: {df.shape}")
print(f"列名: {df.columns.tolist()}")

# 解析信号
print("\n【2. 解析心跳信号】")
df['signal'] = df['heartbeat_signals'].apply(lambda x: [float(i) for i in x.split(',')])

signal_length = len(df['signal'][0])
print(f"每个心跳信号的长度: {signal_length}")

X = np.array(df['signal'].tolist())
y = df['label'].values.astype(np.int64)

print(f"特征矩阵形状: {X.shape}")
print(f"标签类别: {np.unique(y)}")

# ==================== 2. 心电图可视化 ====================
print("\n【3. 心电图可视化】")

def plot_ecg(signal, label, title=None, save_path=None):
    """绘制心电图（单条信号）"""
    plt.figure(figsize=(12, 4))
    plt.plot(signal, linewidth=1, color='#FF6B6B')
    plt.xlabel('时间点', fontsize=12)
    plt.ylabel('信号值', fontsize=12)
    if title:
        plt.title(title, fontsize=14)
    else:
        plt.title(f'心跳信号波形 - 类别 {label}', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  已保存: {save_path}")
    plt.show()

def plot_multiple_ecg(df, num_samples=4, save_path=None):
    """绘制多个类别的心电图对比"""
    unique_labels = sorted(df['label'].unique())
    n_samples = min(num_samples, len(unique_labels))

    fig, axes = plt.subplots(n_samples, 1, figsize=(14, 3*n_samples))
    if n_samples == 1:
        axes = [axes]

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

    for i, label in enumerate(unique_labels[:n_samples]):
        sample_idx = df[df['label'] == label].index[0]
        signal = df.loc[sample_idx, 'signal']

        axes[i].plot(signal, linewidth=1, color=colors[i % len(colors)])
        axes[i].set_ylabel(f'类别 {label}', fontsize=10)
        axes[i].grid(True, alpha=0.3)

    axes[0].set_title('不同类别心跳信号波形对比', fontsize=14)
    axes[-1].set_xlabel('时间点', fontsize=12)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"心电图对比图已保存: {save_path}")
    plt.show()

# 绘制单条心电图示例
print("绘制单条心电图示例...")
sample_signal = df['signal'].iloc[0]
sample_label = df['label'].iloc[0]
plot_ecg(sample_signal, int(sample_label),
         title=f'心跳信号波形示例 (类别 {int(sample_label)})',
         save_path=os.path.join(OUTPUT_DIR, 'ecg_sample.png'))

# 绘制多类别对比心电图
print("\n绘制多类别心电图对比...")
plot_multiple_ecg(df, num_samples=4, save_path=os.path.join(OUTPUT_DIR, 'ecg_comparison.png'))

# ==================== 3. 划分数据集 ====================
print("\n【4. 划分训练集和测试集 (8:2)】")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"训练集: {X_train.shape}")
print(f"测试集: {X_test.shape}")

# 转换为张量
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.LongTensor(y_train)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.LongTensor(y_test)

# ==================== 4. 创建DataLoader ====================
class HeartbeatDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

batch_size = 64
train_dataset = HeartbeatDataset(X_train_tensor, y_train_tensor)
test_dataset = HeartbeatDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"训练批次数: {len(train_loader)}")
print(f"测试批次数: {len(test_loader)}")

# ==================== 5. 模型和训练 ====================
model_path = os.path.join(OUTPUT_DIR, 'heartbeat_cnn_model.pth')
model = HeartbeatCNN(input_dim=signal_length, num_classes=4)
model = model.to(device)

# 检查是否已有训练好的模型
if os.path.exists(model_path):
    print(f"\n【5. 加载已有模型】")
    print(f"找到已训练模型: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("✅ 模型加载成功，跳过训练")
    train_losses, test_losses, train_accs, test_accs = None, None, None, None

else:
    print(f"\n【5. 开始训练】")
    print(f"未找到模型文件，将从头训练")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)

    num_epochs = 30
    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []

    for epoch in range(num_epochs):
        # 训练
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()

        train_accuracy = 100 * train_correct / train_total
        train_accs.append(train_accuracy)
        train_losses.append(train_loss / len(train_loader))

        # 测试
        model.eval()
        test_loss = 0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)

                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                test_total += batch_y.size(0)
                test_correct += (predicted == batch_y).sum().item()

        test_accuracy = 100 * test_correct / test_total
        test_accs.append(test_accuracy)
        test_losses.append(test_loss / len(test_loader))

        scheduler.step()

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}] '
                  f'Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_accuracy:.2f}% | '
                  f'Test Loss: {test_losses[-1]:.4f}, Test Acc: {test_accuracy:.2f}%')

    # 保存模型
    torch.save(model.state_dict(), model_path)
    print(f"\n✅ 模型已保存: {model_path}")

    # 绘制训练曲线
    print("\n【6. 训练曲线】")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(test_losses, label='Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curves')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(train_accs, label='Train Accuracy')
    ax2.plot(test_accs, label='Test Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curves')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'))
    plt.show()
    print(f"训练曲线已保存: {os.path.join(OUTPUT_DIR, 'training_curves.png')}")

# ==================== 6. 最终评估 ====================
print("\n【7. 最终模型评估】")

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(batch_y.numpy())

# 计算指标
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average='weighted')
recall = recall_score(all_labels, all_preds, average='weighted')
f1 = f1_score(all_labels, all_preds, average='weighted')

print(f"\n最终测试集结果:")
print(f"  准确率 (Accuracy): {accuracy*100:.2f}%")
print(f"  精确率 (Precision): {precision*100:.2f}%")
print(f"  召回率 (Recall): {recall*100:.2f}%")
print(f"  F1分数 (F1-Score): {f1*100:.2f}%")

# 混淆矩阵
cm = confusion_matrix(all_labels, all_preds)
print(f"\n混淆矩阵:")
print(cm)

# 可视化混淆矩阵
plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Confusion Matrix', fontsize=14)
plt.colorbar()
classes = [0, 1, 2, 3]
plt.xticks(classes, classes)
plt.yticks(classes, classes)

for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(j, i, cm[i, j], ha='center', va='center', color='red', fontsize=12)

plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
plt.show()
print(f"混淆矩阵已保存: {os.path.join(OUTPUT_DIR, 'confusion_matrix.png')}")

# ==================== 7. 心电图预测示例 ====================
print("\n【8. 心电图预测示例】")

# 从每个类别中选一个样本（确保4个不同类别）
num_examples = 4
sample_indices = []
colors_map = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

# 从每个类别中选一个样本
for label in range(4):  # 类别 0,1,2,3
    # 找到该类别的第一个测试样本
    idx = np.where(y_test == label)[0][0]
    sample_indices.append(idx)

fig, axes = plt.subplots(num_examples, 1, figsize=(12, 3*num_examples))
if num_examples == 1:
    axes = [axes]

for i, idx in enumerate(sample_indices):
    signal = X_test[idx]
    true_label = y_test[idx]

    # 预测
    with torch.no_grad():
        input_tensor = torch.FloatTensor(signal).unsqueeze(0).to(device)
        output = model(input_tensor)
        pred_label = torch.argmax(output, dim=1).item()

    # 绘制
    color = 'green' if pred_label == true_label else 'red'
    axes[i].plot(signal, linewidth=1, color=colors_map[i])
    axes[i].set_ylabel('信号值', fontsize=10)
    axes[i].set_title(f'类别 {i}: 真实类别={true_label}, 预测类别={pred_label} {"✅" if pred_label==true_label else "❌"}',
                       fontsize=11, color=color)
    axes[i].grid(True, alpha=0.3)

axes[-1].set_xlabel('时间点', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ecg_predictions.png'))
plt.show()
print(f"预测示例图已保存: {os.path.join(OUTPUT_DIR, 'ecg_predictions.png')}")

# ==================== 8. 总结 ====================
print("\n" + "="*60)
print("实验总结")
print("="*60)
print(f"""
数据信息:
  - 总样本数: {len(df):,}
  - 信号长度: {signal_length}
  - 类别数量: 4

模型信息:
  - 模型结构: 3层1D-CNN
  - 参数量: {sum(p.numel() for p in model.parameters()):,}

实验结果:
  - 测试集准确率: {accuracy*100:.2f}%
  - F1分数: {f1*100:.2f}%

输出文件（保存在 {OUTPUT_DIR}/）:
  - ecg_sample.png              (单条心电图)
  - ecg_comparison.png          (多类别心电图对比)
  - ecg_predictions.png         (预测结果示例)
  - confusion_matrix.png        (混淆矩阵)
  - training_curves.png         (训练曲线)
  - heartbeat_cnn_model.pth     (模型文件)
""")

print("\n✅ 实验一完成！")