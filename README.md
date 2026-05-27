```markdown
# 实验一：心跳信号分类预测

阿里天池比赛项目（比赛已停止）

## Python版本

Python 3.8 及以上

## 目录结构
心跳信号分类预测/
│
├── main.py                # 原始版本
├── main_improved.py       # 改进版本
├── outputs/               # 原始版本输出
└── outputs_improved/      # 改进版本输出
```
```

## 模型说明

| 版本 | 模型结构 | 准确率 |
|------|----------|--------|
| 原始版 | 3层1D-CNN | ~99.0% |
| 改进版 | 4层CNN + 残差连接 + SE注意力 | 99.64% |

## 环境依赖

```bash
pip install numpy pandas matplotlib scikit-learn torch
```

## 运行

```bash
python main.py              # 原始版本
python main_improved.py     # 改进版本
```

## 数据集

`data/train.csv` - 心跳信号（10万条，长度205）