import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ================= 1. 全局配置与可复现性设置 =================
OUTPUT_DIR = "outputs_improved"
MODEL_PATH = os.path.join(OUTPUT_DIR, "heartbeat_cnn.pth")
TRAIN_LOSS_PATH = os.path.join(OUTPUT_DIR, "train_losses.npy")
TEST_LOSS_PATH = os.path.join(OUTPUT_DIR, "test_losses.npy")
TRAIN_ACC_PATH = os.path.join(OUTPUT_DIR, "train_accs.npy")
TEST_ACC_PATH = os.path.join(OUTPUT_DIR, "test_accs.npy")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {DEVICE}")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================= 2. 数据加载与【无泄露】预处理 =================
def load_and_preprocess(data_path="data/train.csv"):
    print("正在加载数据...")
    df = pd.read_csv(data_path)

    X = np.array(df["heartbeat_signals"].apply(lambda x: list(map(float, x.split(",")))).tolist())
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"训练集大小: {X_train_scaled.shape[0]}, 测试集大小: {X_test_scaled.shape[0]}")
    return X_train_scaled, X_test_scaled, y_train, y_test, X  # 额外返回原始X用于绘图


# ================= 3. 1D-CNN 模型定义 =================
class HeartbeatCNN(nn.Module):
    def __init__(self, input_len=205, num_classes=4):
        super(HeartbeatCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.classifier(x)
        return x


# ================= 4. 心跳信号波形绘制（新增） =================
def plot_heartbeat_signals(X_raw, y, num_samples_per_class=3):
    """
    从每个类别中随机抽取样本绘制心跳信号波形图
    使用原始未标准化的数据，保留真实生理波形特征
    """
    plt.figure(figsize=(15, 10))
    class_names = ["Normal", "Abnormal A", "Abnormal B", "Abnormal C"]

    for cls_idx in range(4):
        cls_indices = np.where(y == cls_idx)[0]
        selected_indices = np.random.choice(cls_indices, size=min(num_samples_per_class, len(cls_indices)),
                                            replace=False)

        for i, idx in enumerate(selected_indices):
            plt.subplot(4, num_samples_per_class, cls_idx * num_samples_per_class + i + 1)
            plt.plot(X_raw[idx], linewidth=0.8, color=plt.cm.tab10(cls_idx))
            plt.title(f"{class_names[cls_idx]} (Sample {i + 1})", fontsize=9)
            plt.xticks([])
            if i == 0:
                plt.ylabel("Amplitude")

    plt.suptitle("Heartbeat Signal Samples by Class (Raw Data)", fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "heartbeat_signals.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"💓 心跳信号波形图已保存至: {save_path}")


# ================= 5. 评估与可视化函数 =================
def evaluate_and_visualize(model, test_loader, train_losses, test_losses, train_accs, test_accs, X_raw, y_raw):
    # 绘制心跳信号波形图（新增调用）
    plot_heartbeat_signals(X_raw, y_raw)

    # 绘制Loss与Accuracy曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.title("Loss Curves (No Data Leakage)")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train Acc")
    plt.plot(test_accs, label="Test Acc")
    plt.title("Accuracy Curves")
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves_fixed.png"))
    plt.show()

    # 计算详细评估指标与混淆矩阵
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    print("\n===== 最终测试集评估指标 =====")
    print(f"Accuracy:  {accuracy_score(all_labels, all_preds):.4f}")
    print(f"Precision: {precision_score(all_labels, all_preds, average='macro'):.4f}")
    print(f"Recall:    {recall_score(all_labels, all_preds, average='macro'):.4f}")
    print(f"F1-Score:  {f1_score(all_labels, all_preds, average='macro'):.4f}")

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Fixed)")
    plt.colorbar()
    tick_marks = np.arange(4)
    plt.xticks(tick_marks, tick_marks)
    plt.yticks(tick_marks, tick_marks)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_fixed.png"))
    plt.show()


# ================= 6. 主流程 =================
def main():
    # 加载数据（返回原始X用于心跳图绘制）
    X_train, X_test, y_train, y_test, X_raw = load_and_preprocess()
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    model = HeartbeatCNN().to(DEVICE)

    if os.path.exists(MODEL_PATH):
        print(f"\n✅ 检测到已有模型文件: {MODEL_PATH}")
        print("⏭️  跳过训练阶段，直接加载模型进行评估...")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

        train_losses = np.load(TRAIN_LOSS_PATH).tolist()
        test_losses = np.load(TEST_LOSS_PATH).tolist()
        train_accs = np.load(TRAIN_ACC_PATH).tolist()
        test_accs = np.load(TEST_ACC_PATH).tolist()
    else:
        print("\n🚀 未检测到模型文件，开始训练...")
        train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

        train_losses, test_losses = [], []
        train_accs, test_accs = [], []

        EPOCHS = 30
        for epoch in range(EPOCHS):
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            scheduler.step()
            avg_train_loss = running_loss / len(train_loader)
            train_acc = correct / total

            model.eval()
            test_loss, test_correct, test_total = 0.0, 0, 0
            with torch.no_grad():
                for inputs, labels in test_loader:
                    inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    test_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    test_total += labels.size(0)
                    test_correct += (predicted == labels).sum().item()

            avg_test_loss = test_loss / len(test_loader)
            test_acc = test_correct / test_total

            train_losses.append(avg_train_loss)
            test_losses.append(avg_test_loss)
            train_accs.append(train_acc)
            test_accs.append(test_acc)

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.4f} | Test Loss: {avg_test_loss:.4f} Acc: {test_acc:.4f}")

        torch.save(model.state_dict(), MODEL_PATH)
        np.save(TRAIN_LOSS_PATH, np.array(train_losses))
        np.save(TEST_LOSS_PATH, np.array(test_losses))
        np.save(TRAIN_ACC_PATH, np.array(train_accs))
        np.save(TEST_ACC_PATH, np.array(test_accs))
        print(f"\n💾 模型及训练记录已保存至 {OUTPUT_DIR}/")

    # 传入原始数据用于心跳图绘制
    evaluate_and_visualize(model, test_loader, train_losses, test_losses, train_accs, test_accs, X_raw, y_train)


if __name__ == "__main__":
    main()