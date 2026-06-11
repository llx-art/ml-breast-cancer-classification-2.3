"""
models.py — 乳腺癌分类模型定义
===============================
基础模型 (6 种):
  1. 逻辑回归 (Logistic Regression)
  2. K 近邻 (K-Nearest Neighbors)
  3. 支持向量机 (SVM)
  4. 随机森林 (Random Forest)
  5. 梯度提升树 (Gradient Boosting)
  6. 高斯朴素贝叶斯 (Gaussian Naive Bayes)

进阶模型:
  7. XGBoost
  8. LightGBM
  9. 多层感知机 (MLPClassifier)
  10. 深度神经网络 (TensorFlow/Keras)

优化模型:
  - 超参数调优版 (GridSearchCV)
  - 集成模型 (VotingClassifier / StackingClassifier)
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier,
                               VotingClassifier,
                               StackingClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.config import config
from src.logger import get_logger

logger = get_logger(__name__)


# ============================================================
# 基础分类器
# ============================================================
def get_base_classifiers() -> dict:
    """返回 6 种基础分类器。

    Returns:
        dict: {模型名: 分类器实例}。
    """
    return {
        '逻辑回归 (LR)': LogisticRegression(
            max_iter=config.LR_MAX_ITER, random_state=config.RANDOM_STATE, C=config.LR_C
        ),
        'K近邻 (KNN)': KNeighborsClassifier(
            n_neighbors=config.KNN_N_NEIGHBORS, weights=config.KNN_WEIGHTS, metric='minkowski'
        ),
        '支持向量机 (SVM)': SVC(
            kernel=config.SVM_KERNEL, C=config.SVM_C, gamma='scale', probability=True,
            random_state=config.RANDOM_STATE
        ),
        '随机森林 (RF)': RandomForestClassifier(
            n_estimators=config.RF_N_ESTIMATORS, max_depth=config.RF_MAX_DEPTH,
            min_samples_split=config.RF_MIN_SAMPLES_SPLIT,
            random_state=config.RANDOM_STATE, n_jobs=-1
        ),
        '梯度提升树 (GBDT)': GradientBoostingClassifier(
            n_estimators=config.GBDT_N_ESTIMATORS, learning_rate=config.GBDT_LEARNING_RATE,
            max_depth=config.GBDT_MAX_DEPTH,
            random_state=config.RANDOM_STATE
        ),
        '朴素贝叶斯 (GNB)': GaussianNB(),
    }


# ============================================================
# 进阶分类器
# ============================================================
def get_advanced_classifiers() -> dict:
    """返回额外进阶模型。

    Returns:
        dict: {模型名: 分类器实例}。
    """
    models = {}

    # --- XGBoost ---
    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = XGBClassifier(
            n_estimators=config.XGB_N_ESTIMATORS, learning_rate=config.XGB_LEARNING_RATE,
            max_depth=config.XGB_MAX_DEPTH,
            use_label_encoder=False, eval_metric='logloss',
            random_state=config.RANDOM_STATE, verbosity=0
        )
    except ImportError:
        logger.warning('XGBoost 未安装，跳过。请运行: pip install xgboost')

    # --- LightGBM ---
    try:
        from lightgbm import LGBMClassifier
        models['LightGBM'] = LGBMClassifier(
            n_estimators=config.LGB_N_ESTIMATORS, learning_rate=config.LGB_LEARNING_RATE,
            max_depth=config.LGB_MAX_DEPTH,
            random_state=config.RANDOM_STATE, verbose=-1
        )
    except ImportError:
        logger.warning('LightGBM 未安装，跳过。请运行: pip install lightgbm')

    # --- 多层感知机 (scikit-learn) ---
    models['MLP (神经网络)'] = MLPClassifier(
        hidden_layer_sizes=config.MLP_HIDDEN_LAYERS,
        activation='relu',
        solver='adam',
        alpha=config.MLP_ALPHA,
        batch_size=32,
        learning_rate='adaptive',
        max_iter=config.MLP_MAX_ITER,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=config.RANDOM_STATE
    )

    return models


# ============================================================
# 深度学习模型 (TensorFlow/Keras)
# ============================================================
def build_dnn_model(input_dim: int):
    """
    构建 Keras 深度神经网络模型。

    结构:
      - Dense(128) + BN + Dropout(0.3)
      - Dense(64) + BN + Dropout(0.3)
      - Dense(32) + BN + Dropout(0.2)
      - Dense(1, sigmoid)

    Args:
        input_dim: 输入特征维度。

    Returns:
        tf.keras.Model 实例，或 None (如果 TensorFlow 未安装)。
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        logger.warning('TensorFlow 未安装，跳过 DNN。请运行: pip install tensorflow')
        return None

    arch = config.DNN_ARCHITECTURE
    dropouts = config.DNN_DROPOUT_RATES
    l2_reg = config.DNN_L2_REG
    lr = config.DNN_LEARNING_RATE

    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(arch[0], activation='relu',
                     kernel_regularizer=keras.regularizers.l2(l2_reg)),
        layers.BatchNormalization(),
        layers.Dropout(dropouts[0]),
        layers.Dense(arch[1], activation='relu',
                     kernel_regularizer=keras.regularizers.l2(l2_reg)),
        layers.BatchNormalization(),
        layers.Dropout(dropouts[1]),
        layers.Dense(arch[2], activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(dropouts[2]),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    return model


# ============================================================
# 超参数调优版模型 (GridSearchCV)
# ============================================================
def get_tuned_classifiers(X_train, y_train) -> dict:
    """
    对经典算法进行 GridSearchCV 超参数调优。

    Args:
        X_train: 训练集特征。
        y_train: 训练集标签。

    Returns:
        dict: {模型名: 已训练的最佳模型}。
    """
    param_grids = {
        '逻辑回归 (优化)': (
            LogisticRegression(max_iter=config.LR_MAX_ITER, random_state=config.RANDOM_STATE),
            {'C': [0.01, 0.1, 1.0, 10.0], 'solver': ['liblinear', 'lbfgs']}
        ),
        'SVM (优化)': (
            SVC(probability=True, random_state=config.RANDOM_STATE),
            {'C': [0.1, 1.0, 10.0], 'gamma': ['scale', 'auto', 0.01],
             'kernel': ['rbf', 'linear']}
        ),
        '随机森林 (优化)': (
            RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1),
            {'n_estimators': [100, 200], 'max_depth': [5, 10, 15, None],
             'min_samples_split': [2, 5, 10]}
        ),
        'GBDT (优化)': (
            GradientBoostingClassifier(random_state=config.RANDOM_STATE),
            {'n_estimators': [100, 200], 'learning_rate': [0.05, 0.1, 0.2],
             'max_depth': [3, 5], 'subsample': [0.8, 1.0]}
        ),
    }

    tuned = {}
    for name, (estimator, param_grid) in param_grids.items():
        logger.info('  [超参数调优] %s ...', name)
        grid = GridSearchCV(
            estimator, param_grid,
            cv=config.GRIDSEARCH_CV, scoring=config.GRIDSEARCH_SCORING,
            n_jobs=-1, verbose=0
        )
        grid.fit(X_train, y_train)
        tuned[name] = grid.best_estimator_
        logger.info('    最佳参数: %s', grid.best_params_)
        logger.info('    最佳 CV 得分: %.4f', grid.best_score_)

    return tuned


# ============================================================
# 集成模型
# ============================================================
def build_ensemble_models(base_classifiers: dict) -> dict:
    """
    构建 Voting 和 Stacking 集成模型。

    Args:
        base_classifiers: 基础分类器字典 {名称: 模型}。

    Returns:
        dict: {集成模型名: 模型}。
    """
    estimators = [(name, model) for name, model in base_classifiers.items()
                  if hasattr(model, 'predict_proba')]
    ensembles = {}

    if len(estimators) >= 3:
        ensembles['Voting (软投票)'] = VotingClassifier(
            estimators=estimators[:5],
            voting='soft', n_jobs=-1
        )
        ensembles['Voting (硬投票)'] = VotingClassifier(
            estimators=estimators[:5],
            voting='hard'
        )
        ensembles['Stacking'] = StackingClassifier(
            estimators=estimators[:5],
            final_estimator=LogisticRegression(
                max_iter=1000, random_state=config.RANDOM_STATE
            ),
            cv=config.GRIDSEARCH_CV, n_jobs=-1
        )

    return ensembles


# ============================================================
# 获取所有分类器（合并）
# ============================================================
def get_all_classifiers() -> dict:
    """获取所有分类器（基础 + 进阶），用于主训练流程。

    Returns:
        dict: {模型名: 分类器实例}。
    """
    models = {}
    models.update(get_base_classifiers())
    models.update(get_advanced_classifiers())
    return models


def get_classifier_info() -> dict:
    """返回各分类器的一句话描述。"""
    return {
        '逻辑回归 (LR)': '线性分类器，L2正则化，适合线性可分数据',
        'K近邻 (KNN)': 'k=5 距离加权投票，非参数懒惰学习',
        '支持向量机 (SVM)': 'RBF核最大化间隔分类器，probability=True',
        '随机森林 (RF)': '100棵树 Bagging集成，max_depth=10',
        '梯度提升树 (GBDT)': '100轮 Boosting，learning_rate=0.1',
        '朴素贝叶斯 (GNB)': '高斯朴素贝叶斯，假设特征条件独立',
        'XGBoost': '极端梯度提升，正则化Boosting',
        'LightGBM': '轻量梯度提升，leaf-wise树生长',
        'MLP (神经网络)': '3隐层(64-32-16) ReLU+Adam+EarlyStopping',
    }


# ============================================================
# 自测
# ============================================================
if __name__ == '__main__':
    from sklearn.datasets import load_breast_cancer
    from src.logger import setup_logging
    setup_logging(log_file=config.log_path)

    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)

    logger.info('=== 基础分类器 ===')
    for name, model in get_base_classifiers().items():
        logger.info('  %s: %s', name, type(model).__name__)

    logger.info('=== 进阶分类器 ===')
    for name, model in get_advanced_classifiers().items():
        logger.info('  %s: %s', name, type(model).__name__)
