"""
main_improved.py - 心跳信号分类改进版

改进点：
1. 损失函数详细说明（实验报告重点）
2. 类别不均衡处理（加权交叉熵）
3. 数据增强（噪声 + 幅度缩放）
4. 改进模型（残差连接 + SE注意力）
5. 余弦退火学习率
6. 早停机制
7. 完整可视化（心电图、训练曲线、混淆矩阵、t-SNE）

输出目录：outputs_improved/
输出文件：
  - improved_model.pth          模型文件
  - ecg_sample.png              单条心电图
  - ecg_comparison.png          多类别心电图对比
  - ecg_predictions.png         预测结果示例
  - training_curves.png         训练曲线
  - confusion_matrix_improved.png  混淆矩阵
  - tsne_features.png           t-SNE特征可视化
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.manifold import TSNE
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置 ====================
OUTPUT_DIR = 'outputs_improved'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 随机种子
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")
print(f"输出目录: {OUTPUT_DIR}/")

# ==================== 损失函数详细说明 ====================
"""
【实验报告必写内容】损失函数说明

1. 为什么用交叉熵损失？
   - 适用于多分类问题（本实验是4分类）
   - 输出层不需要额外激活函数
   - 梯度稳定，易于优化

2. 交叉熵损失公式：
   L_CE = -1/N * Σ log(p(y_i | x_i))

3. 类别不均衡问题处理：加权交叉熵损失
   L_WCE = -1/N * Σ w_{y_i} * log(p(y_i | x_i))
   权重计算：w_c = K / count(c)  (K=4)
   - 样本少的类别权重高 → 模型更关注
   - 样本多的类别权重低 → 降低影响
"""

# ==================== Focal Loss（可选）====================
class FocalLoss(nn.Module):
    """Focal Loss - 让模型更关注难分类样本"""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()

# ==================== 数据增强 ====================
class DataAugmentation:
    """数据增强类 - 扩充训练数据，提高模型泛化能力"""

    @staticmethod
    def add_noise(signal, noise_level=0.01):
        """添加高斯噪声"""
        noise = np.random.normal(0, noise_level, signal.shape)
        return signal + noise

    @staticmethod
    def scale_amplitude(signal, scale_range=(0.8, 1.2)):
        """幅度缩放"""
        scale = np.random.uniform(scale_range[0], scale_range[1])
        return signal * scale

    def apply(self, signal, prob=0.5):
        """随机应用数据增强"""
        signal_aug = signal.copy()
        if np.random.random() < prob:
            signal_aug = self.add_noise(signal_aug)
        if np.random.random() < prob:
            signal_aug = self.scale_amplitude(signal_aug)
        return signal_aug

augmentation = DataAugmentation()

# ==================== SE注意力模块 ====================
class SEScale(nn.Module):
    """SE注意力机制 - 自动学习每个通道的重要性"""
    def __init__(self, channels, reduction=16):
        super(SEScale, self).__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.fc(x).unsqueeze(-1)
        return x * weight

# ==================== 改进版模型 ====================
class ImprovedHeartbeatCNN(nn.Module):
    """
    改进版1D-CNN模型
    改进点：残差连接、SE注意力、更深网络
    """
    def __init__(self, input_dim, num_classes=4):
        super(ImprovedHeartbeatCNN, self).__init__()

        # 第一层
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)

        # 第二层（残差块）
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.shortcut2 = nn.Conv1d(32, 64, kernel_size=1)

        # 第三层（残差块）
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.shortcut3 = nn.Conv1d(64, 128, kernel_size=1)

        # SE注意力
        self.se = SEScale(128, reduction=16)

        # 公共层
        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        # 全连接层
        self.flatten_dim = 128 * (input_dim // 8)
        self.fc1 = nn.Linear(self.flatten_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)

        # 第一层
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        # 第二层（残差）
        identity = x
        x = self.relu(self.bn2(self.conv2(x)))
        identity = self.shortcut2(identity)
        x = self.relu(x + identity)
        x = self.pool(x)

        # 第三层（残差）
        identity = x
        x = self.relu(self.bn3(self.conv3(x)))
        identity = self.shortcut3(identity)
        x = self.relu(x + identity)
        x = self.pool(x)

        # SE注意力
        x = self.se(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x

# ==================== 早停机制 ====================
class EarlyStopping:
    """早停：验证集loss连续patience轮不下降时停止"""
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

# ==================== 1. 加载数据 ====================
print("\n" + "="*60)
print("心跳信号分类 - 改进版")
print("="*60)

print("\n【1. 加载数据】")
df = pd.read_csv('data/train.csv')
print(f"原始数据形状: {df.shape}")

# 解析信号
print("\n【2. 解析心跳信号】")
df['signal'] = df['heartbeat_signals'].apply(lambda x: [float(i) for i in x.split(',')])
signal_length = len(df['signal'][0])
print(f"信号长度: {signal_length}")

X = np.array(df['signal'].tolist())
y = df['label'].values.astype(np.int64)
print(f"特征矩阵: {X.shape}")
print(f"标签类别: {np.unique(y)}")

# ==================== 2. 数据增强 ====================
print("\n【3. 数据增强】")
augment_factor = 2

X_augmented = []
y_augmented = []

for i in range(len(X)):
    X_augmented.append(X[i])
    y_augmented.append(y[i])
    for _ in range(augment_factor - 1):
        X_augmented.append(augmentation.apply(X[i]))
        y_augmented.append(y[i])

X = np.array(X_augmented)
y = np.array(y_augmented)
print(f"数据增强后: {X.shape}（扩充了{augment_factor}倍）")

# ==================== 3. 划分数据集 ====================
print("\n【4. 划分数据集】")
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

# ==================== 4. DataLoader ====================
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

# ==================== 5. 初始化模型 ====================
print("\n【5. 初始化改进版模型】")
model = ImprovedHeartbeatCNN(input_dim=signal_length, num_classes=4)
model = model.to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"模型参数量: {total_params:,}")

# ==================== 6. 损失函数和优化器 ====================
print("\n【6. 设置损失函数】")

# 计算类别权重（处理类别不均衡）
class_counts = np.bincount(y_train)
print(f"各类别样本数: {class_counts}")

class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * len(class_counts)
class_weights_tensor = torch.FloatTensor(class_weights).to(device)

print(f"类别权重: {class_weights} (样本少的类别权重更高)")

# 加权交叉熵损失
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# 优化器
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

# 余弦退火学习率
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

# 早停
early_stopping = EarlyStopping(patience=5)

# ==================== 7. 训练 ====================
print("\n【7. 开始训练】")

model_path = os.path.join(OUTPUT_DIR, 'improved_model.pth')
train_losses, test_losses = [], []
train_accs, test_accs = [], []

if os.path.exists(model_path):
    print(f"找到已训练模型: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("✅ 跳过训练，直接评估")

    # 需要重新计算测试集预测结果用于后续可视化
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

else:
    num_epochs = 30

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

        train_acc = 100 * train_correct / train_total
        train_accs.append(train_acc)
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

        test_acc = 100 * test_correct / test_total
        test_accs.append(test_acc)
        test_losses.append(test_loss / len(test_loader))

        scheduler.step()
        early_stopping(test_losses[-1])

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}] Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')

        if early_stopping.early_stop:
            print(f"早停于 epoch {epoch+1}")
            break

    # 保存模型
    torch.save(model.state_dict(), model_path)
    print(f"\n✅ 模型已保存: {model_path}")

    # 保存训练曲线图
    print("\n【保存训练曲线】")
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
    plt.close()
    print(f"训练曲线已保存: {os.path.join(OUTPUT_DIR, 'training_curves.png')}")

    # 获取最终预测结果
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

# ==================== 8. 最终评估 ====================
print("\n【8. 最终评估】")

accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average='weighted')
recall = recall_score(all_labels, all_preds, average='weighted')
f1 = f1_score(all_labels, all_preds, average='weighted')

print(f"\n改进版结果:")
print(f"  准确率: {accuracy*100:.2f}%")
print(f"  精确率: {precision*100:.2f}%")
print(f"  召回率: {recall*100:.2f}%")
print(f"  F1分数: {f1*100:.2f}%")

# 混淆矩阵
cm = confusion_matrix(all_labels, all_preds)
print(f"\n混淆矩阵:")
print(cm)

# 可视化混淆矩阵
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap='Blues')
plt.title('Confusion Matrix (Improved)', fontsize=14)
plt.colorbar()
classes = [0, 1, 2, 3]
plt.xticks(classes, classes)
plt.yticks(classes, classes)

for i in range(4):
    for j in range(4):
        plt.text(j, i, cm[i, j], ha='center', va='center', color='red', fontsize=12)

plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix_improved.png'))
plt.close()
print(f"混淆矩阵已保存: {os.path.join(OUTPUT_DIR, 'confusion_matrix_improved.png')}")

# ==================== 9. 心电图可视化 ====================
print("\n【9. 心电图可视化】")

# 9.1 单条心电图示例
sample_idx = 0
sample_signal = X_test[sample_idx]
sample_true = all_labels[sample_idx]
sample_pred = all_preds[sample_idx]

plt.figure(figsize=(12, 4))
plt.plot(sample_signal, linewidth=1, color='#FF6B6B')
plt.xlabel('时间点', fontsize=12)
plt.ylabel('信号值', fontsize=12)
plt.title(f'心跳信号波形示例 (真实类别={sample_true}, 预测类别={sample_pred})', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ecg_sample.png'))
plt.close()
print(f"单条心电图已保存: {os.path.join(OUTPUT_DIR, 'ecg_sample.png')}")

# 9.2 多类别心电图对比
unique_labels = np.unique(all_labels)
fig, axes = plt.subplots(len(unique_labels), 1, figsize=(12, 3*len(unique_labels)))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

for i, label in enumerate(unique_labels):
    # 找到该类别的第一个测试样本
    idx = np.where(np.array(all_labels) == label)[0][0]
    axes[i].plot(X_test[idx], linewidth=1, color=colors[i])
    axes[i].set_ylabel(f'类别 {label}', fontsize=10)
    axes[i].grid(True, alpha=0.3)

axes[0].set_title('不同类别心跳信号波形对比', fontsize=14)
axes[-1].set_xlabel('时间点', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ecg_comparison.png'))
plt.close()
print(f"多类别对比图已保存: {os.path.join(OUTPUT_DIR, 'ecg_comparison.png')}")

# 9.3 预测结果示例（改进版：从每个类别中选一个样本）
num_examples = 4
sample_indices = []
colors_map = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

# 从每个类别中选一个样本
for label in range(4):  # 类别 0,1,2,3
    # 找到该类别的第一个测试样本
    idx = np.where(np.array(all_labels) == label)[0][0]
    sample_indices.append(idx)

fig, axes = plt.subplots(num_examples, 1, figsize=(12, 3*num_examples))
if num_examples == 1:
    axes = [axes]

for i, idx in enumerate(sample_indices):
    signal = X_test[idx]
    true_label = all_labels[idx]
    pred_label = all_preds[idx]

    color = 'green' if pred_label == true_label else 'red'
    axes[i].plot(signal, linewidth=1, color=colors_map[i])
    axes[i].set_ylabel('信号值', fontsize=10)
    axes[i].set_title(f'类别 {i}: 真实类别={true_label}, 预测类别={pred_label} {"✅" if pred_label==true_label else "❌"}',
                       fontsize=11, color=color)
    axes[i].grid(True, alpha=0.3)

axes[-1].set_xlabel('时间点', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ecg_predictions.png'))
plt.close()
print(f"预测示例图已保存: {os.path.join(OUTPUT_DIR, 'ecg_predictions.png')}")

# ==================== 10. t-SNE特征可视化 ====================
print("\n【10. t-SNE特征可视化】")
print("正在提取特征（可能需要1-2分钟）...")

model.eval()
features = []

with torch.no_grad():
    for batch_X, _ in test_loader:
        batch_X = batch_X.to(device)
        # 提取中间层特征（fc2输出）
        x = batch_X.unsqueeze(1)
        x = model.relu(model.bn1(model.conv1(x)))
        x = model.pool(x)
        x = model.relu(model.bn2(model.conv2(x)))
        x = model.pool(x)
        x = model.relu(model.bn3(model.conv3(x)))
        x = model.pool(x)
        x = x.view(x.size(0), -1)
        x = model.relu(model.fc1(x))
        x = model.fc2(x)
        features.extend(x.cpu().numpy())

features = np.array(features)
labels = np.array(all_labels)

print(f"特征矩阵形状: {features.shape}")
print("正在计算t-SNE（可能需要2-3分钟）...")

# 如果样本太多，采样5000个加速
if len(features) > 5000:
    sample_size = 5000
    indices = np.random.choice(len(features), sample_size, replace=False)
    features_sample = features[indices]
    labels_sample = labels[indices]
    print(f"采样 {sample_size} 个样本进行t-SNE")
else:
    features_sample = features
    labels_sample = labels

tsne = TSNE(n_components=2, random_state=42, perplexity=30)
features_2d = tsne.fit_transform(features_sample)

plt.figure(figsize=(10, 8))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
for i in range(4):
    mask = labels_sample == i
    plt.scatter(features_2d[mask, 0], features_2d[mask, 1],
                c=colors[i], label=f'类别 {i}', alpha=0.6, s=20)
plt.xlabel('t-SNE 维度1', fontsize=12)
plt.ylabel('t-SNE 维度2', fontsize=12)
plt.title('t-SNE 特征可视化（改进版模型）', fontsize=14)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'tsne_features.png'))
plt.close()
print(f"t-SNE图已保存: {os.path.join(OUTPUT_DIR, 'tsne_features.png')}")

# ==================== 11. 损失函数说明 ====================
print("\n" + "="*60)
print("损失函数说明（实验报告必写）")
print("="*60)
print("""
【损失函数：加权交叉熵损失】

1. 公式：
   L = -1/N * Σ w_{y_i} * log(p(y_i | x_i))

2. 权重计算：
   w_c = K / count(c)
   其中 K=4（类别数），count(c)为c类样本数

3. 本实验权重：
""" + f"""
   类别0: {class_weights[0]:.4f}（样本多，权重低）
   类别1: {class_weights[1]:.4f}
   类别2: {class_weights[2]:.4f}
   类别3: {class_weights[3]:.4f}（样本少，权重高）
""")

# ==================== 12. 总结 ====================
print("\n" + "="*60)
print("实验总结")
print("="*60)
print(f"""
数据信息:
  - 总样本数: {len(df):,}
  - 信号长度: {signal_length}
  - 类别数量: 4

模型信息:
  - 模型结构: 4层1D-CNN + 残差连接 + SE注意力
  - 参数量: {total_params:,}

实验结果:
  - 测试集准确率: {accuracy*100:.2f}%
  - F1分数: {f1*100:.2f}%

输出文件（保存在 {OUTPUT_DIR}/）:
  - improved_model.pth              模型文件
  - ecg_sample.png                  单条心电图
  - ecg_comparison.png              多类别心电图对比
  - ecg_predictions.png             预测结果示例
  - training_curves.png             训练曲线
  - confusion_matrix_improved.png   混淆矩阵
  - tsne_features.png               t-SNE特征可视化
""")

print("\n✅ 改进版实验完成！")