```markdown
# 实验一：心跳信号分类预测

阿里天池比赛项目（比赛已停止）

## Python版本

Python 3.8 及以上

## 目录结构
heartbeat-classification/
│
├── main.py                # 原始版本（3层CNN）
├── main_improved.py       # 改进版本（残差+SE注意力）
├── outputs/               # 原始版本输出（模型+图片）
├── outputs_improved/      # 改进版本输出（模型+图片）
└── README.md              # 项目说明
```

```

## 模型说明

| 版本 | 模型结构 | 准确率 |
|------|----------|--------|
| 原始版 | 3层1D-CNN | ~89% |
| 改进版 | 4层CNN + 残差连接 + SE注意力 | 99.64% |

## 改进点

1. 加权交叉熵损失（处理类别不均衡）
2. 数据增强（高斯噪声 + 幅度缩放）
3. 残差连接（解决梯度消失）
4. SE注意力（自动学习通道权重）
5. 余弦退火学习率
6. 早停机制

## 环境依赖

```bash
pip install numpy pandas matplotlib scikit-learn torch
```

## 运行

```bash
# 原始版本
python main.py

# 改进版本
python main_improved.py
```

## 数据集

`data/train.csv` - 心跳信号（10万条，长度205）

数据文件较大，未上传至 GitHub，请自行放置于 `data/` 目录下。

## 输出文件

运行后自动生成 `outputs/` 和 `outputs_improved/` 文件夹，包含：
- 心电图波形图（单条、对比、预测示例）
- 混淆矩阵
- 训练曲线
- t-SNE特征可视化
- 模型文件（.pth）

## 注意事项

- 首次运行自动训练并保存模型，后续运行直接加载
- 有 GPU 会自动使用，CPU 也可运行（约45分钟）

