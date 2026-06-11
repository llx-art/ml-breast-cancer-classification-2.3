"""
evaluator.py — 模型评估与指标计算
==================================
功能:
  - evaluate_single(): 计算单个模型的所有指标
  - evaluate_all(): 批量评估，生成对比 DataFrame
  - build_comparison_table(): 生成横向对比表
  - print_classification_reports(): 打印 sklearn 分类报告
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    matthews_corrcoef, cohen_kappa_score, log_loss
)
import warnings
warnings.filterwarnings('ignore')

from src.logger import get_logger

logger = get_logger(__name__)


def evaluate_single(result: dict, y_train, y_test) -> dict:
    """
    计算单个模型的完整评估指标。

    返回:
        metrics: 包含训练/测试集各项指标的字典
    """
    name = result['name']
    y_tr_pred = result['y_train_pred']
    y_te_pred = result['y_test_pred']
    y_tr_proba = result.get('y_train_proba', None)
    y_te_proba = result.get('y_test_proba', None)

    def calc_metrics(y_true, y_pred, y_proba, prefix=''):
        m = {}
        m[f'{prefix}准确率'] = accuracy_score(y_true, y_pred)
        m[f'{prefix}精确率'] = precision_score(y_true, y_pred, zero_division=0)
        m[f'{prefix}召回率'] = recall_score(y_true, y_pred, zero_division=0)
        m[f'{prefix}F1值'] = f1_score(y_true, y_pred, zero_division=0)
        m[f'{prefix}MCC'] = matthews_corrcoef(y_true, y_pred)
        m[f'{prefix}Cohen Kappa'] = cohen_kappa_score(y_true, y_pred)

        # AUC（需要概率），兼容 sklearn (n,2) 和 Keras (n,1) 两种形状
        if y_proba is not None and y_proba.ndim == 2:
            if y_proba.shape[1] >= 2:
                m[f'{prefix}AUC'] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                m[f'{prefix}AUC'] = roc_auc_score(y_true, y_proba[:, 0])
        elif y_proba is not None and y_proba.ndim == 1:
            m[f'{prefix}AUC'] = roc_auc_score(y_true, y_proba)

        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        m[f'{prefix}混淆矩阵'] = cm
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            m[f'{prefix}特异度'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            m[f'{prefix}PPV'] = tp / (tp + fp) if (tp + fp) > 0 else 0
            m[f'{prefix}NPV'] = tn / (tn + fn) if (tn + fn) > 0 else 0

        # Log Loss
        if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
            try:
                m[f'{prefix}LogLoss'] = log_loss(y_true, y_proba)
            except Exception:
                pass

        return m

    train_metrics = calc_metrics(y_train, y_tr_pred, y_tr_proba, '训练')
    test_metrics = calc_metrics(y_test, y_te_pred, y_te_proba, '测试')

    metrics = {'模型名称': name, '训练时间(s)': result['train_time']}
    metrics.update(train_metrics)
    metrics.update(test_metrics)

    # 泛化差距
    if '训练准确率' in metrics and '测试准确率' in metrics:
        metrics['泛化差距'] = metrics['训练准确率'] - metrics['测试准确率']

    return metrics


def evaluate_all(results: dict, y_train, y_test) -> pd.DataFrame:
    """
    批量评估所有模型，返回指标 DataFrame。
    """
    all_metrics = []
    for name, result in results.items():
        try:
            m = evaluate_single(result, y_train, y_test)
            all_metrics.append(m)
        except Exception as e:
            logger.error('  %s 评估失败: %s', name, e)

    df = pd.DataFrame(all_metrics)
    df = df.set_index('模型名称')

    # 按测试准确率降序排列
    if '测试准确率' in df.columns:
        df = df.sort_values('测试准确率', ascending=False)

    return df


def build_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    构建精简版横向对比表（仅核心指标）。
    """
    core_cols = []
    for prefix in ['训练', '测试']:
        for metric in ['准确率', '精确率', '召回率', 'F1值', 'AUC']:
            col = f'{prefix}{metric}'
            if col in df.columns:
                core_cols.append(col)

    other_cols = ['训练时间(s)', '泛化差距', '测试MCC', '测试Cohen Kappa']
    for c in other_cols:
        if c in df.columns:
            core_cols.append(c)

    available = [c for c in core_cols if c in df.columns]
    return df[available]


def print_classification_reports(results: dict, y_test):
    """打印每个模型的 sklearn 详细分类报告。"""
    for name, result in results.items():
        print(f'\n{"="*60}')
        print(f'  {name} — 分类报告')
        print(f'{"="*60}')
        print(classification_report(
            y_test, result['y_test_pred'],
            target_names=['恶性', '良性'],
            digits=4
        ))


def get_top_models(df: pd.DataFrame, metric: str = '测试准确率', top_n: int = 3) -> list:
    """返回指定指标下 Top-N 模型名称列表。"""
    if metric not in df.columns:
        return []
    return df.sort_values(metric, ascending=False).head(top_n).index.tolist()


# ============================================================
# 自测
# ============================================================
if __name__ == '__main__':
    from sklearn.datasets import load_breast_cancer
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from src.models import get_all_classifiers
    from src.trainer import train_all

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train = StandardScaler().fit_transform(X_train)
    X_test = StandardScaler().transform(X_test)

    results = train_all(get_all_classifiers(), X_train, y_train, X_test, y_test)
    df = evaluate_all(results, y_train, y_test)
    comp = build_comparison_table(df)
    print(comp.to_string(float_format=lambda x: f'{x:.4f}'))
