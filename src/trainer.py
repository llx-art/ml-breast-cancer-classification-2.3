"""
trainer.py — 模型训练与超参数优化
==================================
功能:
  - train_single(): 训练单个模型，返回训练/测试预测结果与耗时
  - train_all(): 批量训练所有分类器
  - train_dnn(): 单独训练 Keras DNN 模型
  - train_optimized(): 训练超参数调优 + 集成模型
"""

import time
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from src.config import config
from src.logger import get_logger

logger = get_logger(__name__)


def train_single(model, X_train, y_train, X_test,
                 model_name: str = '') -> dict:
    """
    训练单个分类器并返回完整结果字典。

    返回:
        result: {
            'name': 模型名称,
            'model': 训练好的模型,
            'train_time': 训练耗时(秒),
            'y_train_pred': 训练集预测,
            'y_test_pred': 测试集预测,
            'y_train_proba': 训练集预测概率(如有),
            'y_test_proba': 测试集预测概率(如有),
        }
    """
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    result = {
        'name': model_name,
        'model': model,
        'train_time': train_time,
        'y_train_pred': y_train_pred,
        'y_test_pred': y_test_pred,
        'y_train_proba': None,
        'y_test_proba': None,
    }

    # 尝试获取预测概率
    try:
        result['y_train_proba'] = model.predict_proba(X_train)
        result['y_test_proba'] = model.predict_proba(X_test)
    except (AttributeError, NotImplementedError):
        pass

    logger.info('  [%s] 训练完成 (%.2fs)', model_name, train_time)
    return result


def train_all(classifiers: dict, X_train, y_train, X_test, y_test) -> dict:
    """
    批量训练所有分类器。

    Args:
        classifiers: {名称: 模型} 字典。
        X_train, y_train, X_test, y_test: 数据。

    Returns:
        dict: {名称: result_dict}。
    """
    results = {}
    for name, model in classifiers.items():
        try:
            results[name] = train_single(model, X_train, y_train, X_test, name)
        except Exception as e:
            logger.error('  %s 训练失败: %s', name, e)
    return results


def train_dnn(X_train, y_train, X_test, y_test,
              epochs: int = None, batch_size: int = None,
              verbose: bool = True) -> dict:
    """
    训练 TensorFlow/Keras 深度神经网络。

    Args:
        X_train, y_train, X_test, y_test: 数据。
        epochs: 最大训练轮数，默认使用 config。
        batch_size: 批量大小，默认使用 config。
        verbose: 是否打印详细输出。

    Returns:
        result 字典（与 train_single 格式一致），失败返回空 dict。
    """
    if epochs is None:
        epochs = config.DNN_EPOCHS
    if batch_size is None:
        batch_size = config.DNN_BATCH_SIZE

    try:
        import tensorflow as tf
        from src.models import build_dnn_model
    except ImportError:
        logger.warning('TensorFlow 未安装，无法训练 DNN')
        return {}

    input_dim = X_train.shape[1]
    model = build_dnn_model(input_dim)
    if model is None:
        return {}

    if verbose:
        model.summary()

    # 转换为 numpy（如果是 DataFrame）
    X_tr = X_train.values if hasattr(X_train, 'values') else X_train
    X_te = X_test.values if hasattr(X_test, 'values') else X_test
    y_tr = y_train.values if hasattr(y_train, 'values') else y_train
    y_te = y_test.values if hasattr(y_test, 'values') else y_test

    t0 = time.time()
    history = model.fit(
        X_tr, y_tr,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_te, y_te),
        verbose=1 if verbose else 0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=config.DNN_EARLY_STOPPING_PATIENCE,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5,
                patience=config.DNN_REDUCE_LR_PATIENCE, min_lr=1e-6
            )
        ]
    )
    train_time = time.time() - t0

    y_train_proba = model.predict(X_tr, verbose=0)
    y_test_proba = model.predict(X_te, verbose=0)
    y_train_pred = (y_train_proba > 0.5).astype(int).flatten()
    y_test_pred = (y_test_proba > 0.5).astype(int).flatten()

    result = {
        'name': 'DNN (深度学习)',
        'model': model,
        'train_time': train_time,
        'y_train_pred': y_train_pred,
        'y_test_pred': y_test_pred,
        'y_train_proba': y_train_proba,
        'y_test_proba': y_test_proba,
        'history': history.history,
    }
    logger.info('  [DNN] 训练完成 (%.1fs, %d epochs)', train_time, len(history.history['loss']))
    return result


def train_optimized(base_results: dict, X_train, y_train, X_test, y_test) -> dict:
    """
    训练优化模型：超参数调优 + 集成学习。

    Args:
        base_results: 基础训练结果（含 model 对象）。
        X_train, y_train, X_test, y_test: 数据。

    Returns:
        dict: {名称: result_dict}。
    """
    from src.models import get_tuned_classifiers, build_ensemble_models

    optimized = {}

    # 1. 超参数调优
    logger.info('--- 超参数调优 (GridSearchCV, %d-fold) ---', config.GRIDSEARCH_CV)
    tuned_models = get_tuned_classifiers(X_train, y_train)
    for name, model in tuned_models.items():
        result = train_single(model, X_train, y_train, X_test, name)
        optimized[name] = result

    # 2. 集成模型
    logger.info('--- 集成模型 ---')
    base_models = {name: r['model'] for name, r in base_results.items()
                   if hasattr(r['model'], 'predict_proba')}
    ensembles = build_ensemble_models(base_models)
    for name, model in ensembles.items():
        result = train_single(model, X_train, y_train, X_test, name)
        optimized[name] = result

    return optimized


# ============================================================
# 自测
# ============================================================
if __name__ == '__main__':
    from sklearn.datasets import load_breast_cancer
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from src.models import get_all_classifiers
    from src.logger import setup_logging

    setup_logging(log_file=config.log_path)

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    X_train = StandardScaler().fit_transform(X_train)
    X_test = StandardScaler().transform(X_test)

    clfs = get_all_classifiers()
    results = train_all(clfs, X_train, y_train, X_test, y_test)
    logger.info('成功训练 %d 个模型', len(results))
    for name, r in results.items():
        acc = (r['y_test_pred'] == y_test).mean()
        logger.info('  %s: Acc=%.4f, Time=%.2fs', name, acc, r['train_time'])
