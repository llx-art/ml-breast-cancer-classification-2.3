# 2.3 威斯康辛州乳腺癌良/恶性肿瘤分类

## 项目概述

基于 Kaggle 威斯康辛州乳腺癌数据集（Breast Cancer Wisconsin），使用 **10+ 种机器学习/深度学习算法** 完成良恶性肿瘤二分类任务，并提供 **交互式 Web 前端界面** 供实时预测与可视化分析。

## 项目结构

```
2.3_breast_cancer/
├── main.py                 # 主训练流程
├── app.py                  # Flask Web 服务
├── requirements.txt        # 依赖包
├── README.md               # 本文件
├── src/
│   ├── data_loader.py      # 数据加载与预处理
│   ├── models.py           # 分类器定义 (基础+进阶+优化)
│   ├── trainer.py          # 模型训练与超参数优化
│   ├── evaluator.py        # 评估指标计算
│   └── visualizer.py       # 可视化图表生成
├── frontend/
│   ├── index.html          # 前端主页面
│   ├── style.css           # 样式表
│   └── script.js           # 前端交互逻辑
├── outputs/
│   ├── figures/            # 生成的可视化图表
│   ├── models/             # 训练好的模型
│   └── comparison_table.csv
└── notebooks/
    └── breast_cancer_classification.ipynb
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行训练流程

```bash
# 完整运行 (所有模型 + 可视化)
python main.py

# 快速验证
python main.py --quick

# 跳过深度学习
python main.py --no-dnn
```

### 3. 启动前端界面

```bash
python app.py
```

浏览器访问 http://localhost:5000

## 算法列表

| 类别 | 模型 | 说明 |
|------|------|------|
| 基础 | 逻辑回归 (LR) | L2正则化线性分类器 |
| 基础 | K近邻 (KNN) | k=5 距离加权投票 |
| 基础 | 支持向量机 (SVM) | RBF核最大化间隔 |
| 基础 | 随机森林 (RF) | 100树 Bagging集成 |
| 基础 | 梯度提升树 (GBDT) | Boosting集成 |
| 基础 | 朴素贝叶斯 (GNB) | 高斯分布假设 |
| 进阶 | XGBoost | 极端梯度提升 |
| 进阶 | LightGBM | 轻量梯度提升 |
| 进阶 | MLP 神经网络 | 3隐层(64-32-16) |
| 进阶 | DNN (深度学习) | TensorFlow/Keras |
| 优化 | GridSearchCV 调优 | 5折交叉验证 |
| 优化 | Voting/Stacking | 模型集成 |

## 前端功能

- 📂 **CSV 上传**: 支持本地 CSV 文件
- 🎲 **随机样本**: 加载数据集随机样本
- ✏️ **手动输入**: 直接输入 30 个特征值
- 🔄 **模型切换**: 下拉栏自由切换所有模型
- 📊 **结果展示**: 良恶性判定、置信度、各类概率
- 📈 **可视化**: 特征热力图、概率分布图、模型指标雷达图

## 数据集

威斯康辛州乳腺癌数据集 (WDBC): 569样本 × 30特征 × 2类别
- 特征: 细胞核的均值/标准误/最差值各10个
- 类别: 恶性(212) / 良性(357)
