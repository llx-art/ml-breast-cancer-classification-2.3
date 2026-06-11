"""
visualizer.py — 可视化模块
===========================
功能:
  - 数据分布可视化
  - 混淆矩阵热力图
  - 性能对比条形图
  - ROC 曲线对比
  - 训练/测试指标雷达图
  - 特征重要性
  - 模型预测热力图
  - 泛化差距分析
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 非交互后端，兼容服务器/无 GUI 环境
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.metrics import (roc_curve, auc, confusion_matrix,
                              precision_recall_curve)
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

from src.config import config
from src.logger import get_logger

logger = get_logger(__name__)

# ============================================================
# 中文字体设置
# ============================================================
for font_name in config.ZH_FONTS:
    try:
        fm.findfont(font_name, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        continue
else:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

sns.set_style('whitegrid')
OUTPUT_DIR = config.FIGURES_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_and_close(fig, filename: str):
    """保存图表并关闭。

    Args:
        fig: matplotlib Figure 对象。
        filename: 输出文件名（不含路径）。
    """
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    logger.info('  [保存] %s', path)


# ============================================================
# 1. 数据分布
# ============================================================
def plot_data_distribution(X, y, feature_names=None):
    """绘制类别分布与特征箱线图。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 类别分布饼图
    unique, counts = np.unique(y, return_counts=True)
    labels = ['恶性', '良性']
    colors = ['#e74c3c', '#2ecc71']
    axes[0].pie(counts, labels=[f'{l}\n({c}样本)' for l, c in zip(labels, counts)],
                colors=colors, autopct='%1.1f%%', startangle=90,
                textprops={'fontsize': 13})
    axes[0].set_title('样本类别分布', fontsize=15, fontweight='bold')

    # 特征分布（选取前 10 个均值特征）
    X_df = pd.DataFrame(X, columns=feature_names) if feature_names else pd.DataFrame(X)
    mean_feats = [c for c in X_df.columns if 'mean' in c.lower()][:10]
    if not mean_feats:
        mean_feats = X_df.columns[:10].tolist()
    data_melt = X_df[mean_feats].melt(var_name='特征', value_name='值')
    sns.boxplot(data=data_melt, x='特征', y='值', palette='Set2', ax=axes[1])
    axes[1].set_title('均值特征分布 (前10个)', fontsize=15, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45, labelsize=8)

    plt.tight_layout()
    save_and_close(fig, '01_data_distribution.png')


# ============================================================
# 2. 混淆矩阵
# ============================================================
def plot_confusion_matrices(results: dict, y_test, top_n: int = 8):
    """绘制所有模型的混淆矩阵网格。"""
    n = min(len(results), top_n)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3))
    axes = axes.flatten() if rows > 1 or cols > 1 else [axes]

    model_names = list(results.keys())[:n]
    for i, name in enumerate(model_names):
        cm = confusion_matrix(y_test, results[name]['y_test_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['恶性', '良性'],
                    yticklabels=['恶性', '良性'],
                    ax=axes[i], cbar=False, annot_kws={'fontsize': 14})
        acc = (results[name]['y_test_pred'] == y_test).mean()
        axes[i].set_title(f'{name}\nAcc={acc:.3f}', fontsize=10)
        axes[i].set_xlabel('预测', fontsize=9)
        axes[i].set_ylabel('实际', fontsize=9)

    # 隐藏多余子图
    for j in range(len(model_names), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    save_and_close(fig, '02_confusion_matrices.png')


# ============================================================
# 3. 性能对比柱状图
# ============================================================
def plot_performance_comparison(df: pd.DataFrame):
    """绘制模型性能对比柱状图。"""
    metrics = ['测试准确率', '测试精确率', '测试召回率', '测试F1值', '测试AUC']
    available = [m for m in metrics if m in df.columns]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(available))
    width = 0.8 / max(len(df), 1)
    colors = plt.cm.tab10.colors

    for i, (model_name, row) in enumerate(df.iterrows()):
        values = [row[m] for m in available]
        bars = ax.bar(x + i * width, values, width, label=model_name,
                      color=colors[i % len(colors)], edgecolor='white', linewidth=0.5)

    ax.set_xticks(x + width * (len(df) - 1) / 2)
    ax.set_xticklabels(available, fontsize=11)
    ax.set_ylim(0.8, 1.02)
    ax.set_ylabel('得分', fontsize=12)
    ax.set_title('模型性能对比 (测试集)', fontsize=15, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8, ncol=2)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_and_close(fig, '03_performance_comparison.png')


# ============================================================
# 4. ROC 曲线
# ============================================================
def plot_roc_curves(results: dict, y_test):
    """绘制所有模型的 ROC 曲线对比图。"""
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.tab10.colors
    for i, (name, result) in enumerate(results.items()):
        y_proba = result.get('y_test_proba', None)
        if y_proba is None:
            continue
        # 获取正类概率，兼容 sklearn (n,2) 和 Keras (n,1) 两种形状
        if y_proba.ndim == 2:
            proba = y_proba[:, 1] if y_proba.shape[1] >= 2 else y_proba[:, 0]
        elif y_proba.ndim == 1:
            proba = y_proba
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2,
                label=f'{name} (AUC={roc_auc:.4f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='随机猜测')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('假阳性率 (FPR)', fontsize=12)
    ax.set_ylabel('真阳性率 (TPR)', fontsize=12)
    ax.set_title('ROC 曲线对比', fontsize=15, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    save_and_close(fig, '04_roc_curves.png')


# ============================================================
# 5. 泛化差距分析
# ============================================================
def plot_generalization_gap(df: pd.DataFrame):
    """绘制训练/测试准确率对比及泛化差距。"""
    if '训练准确率' not in df.columns or '测试准确率' not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df))
    width = 0.35

    ax.bar(x - width / 2, df['训练准确率'], width, label='训练准确率',
           color='#3498db', edgecolor='white')
    ax.bar(x + width / 2, df['测试准确率'], width, label='测试准确率',
           color='#e74c3c', edgecolor='white')

    # 标注泛化差距
    if '泛化差距' in df.columns:
        for i, (idx, row) in enumerate(df.iterrows()):
            gap = row['泛化差距']
            ax.annotate(f'gap={gap:.3f}', (i, max(row['训练准确率'], row['测试准确率']) + 0.005),
                        ha='center', fontsize=8, color='gray')

    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('准确率', fontsize=12)
    ax.set_title('训练 vs 测试准确率 (泛化差距分析)', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_ylim(0.85, 1.05)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_and_close(fig, '05_generalization_gap.png')


# ============================================================
# 6. PCA 降维可视化
# ============================================================
def plot_pca_visualization(X_train, y_train):
    """PCA 降维至 2D 可视化数据分布。"""
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    X_pca = pca.fit_transform(X_train)

    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ['#e74c3c', '#2ecc71']
    labels = ['恶性', '良性']

    for label_val, color, label_name in zip([0, 1], colors, labels):
        mask = y_train == label_val
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=color, label=label_name,
                   alpha=0.6, edgecolors='k', linewidth=0.5, s=60)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} 方差)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} 方差)', fontsize=12)
    ax.set_title('PCA 降维可视化 (训练集)', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    save_and_close(fig, '06_pca_visualization.png')


# ============================================================
# 7. 特征重要性（基于随机森林）
# ============================================================
def plot_feature_importance(result: dict, feature_names: list, top_n: int = 15):
    """绘制特征重要性条形图（需要树模型）。"""
    model = result.get('model', None)
    if model is None:
        return

    importances = None
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_).flatten()
    else:
        return

    indices = np.argsort(importances)[-top_n:][::-1]
    names = [feature_names[i] if feature_names else f'Feat_{i}' for i in indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(top_n), importances[indices], color='#2ecc71', edgecolor='white')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel('重要性', fontsize=12)
    ax.set_title(f'特征重要性 Top-{top_n} ({result["name"]})', fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    save_and_close(fig, '07_feature_importance.png')


# ============================================================
# 8. 综合汇总面板
# ============================================================
def plot_summary_dashboard(df: pd.DataFrame):
    """绘制综合对比汇总面板。"""
    fig = plt.figure(figsize=(16, 10))

    # 左上: 准确率排名
    ax1 = fig.add_subplot(2, 3, 1)
    acc_col = '测试准确率'
    sorted_df = df.sort_values(acc_col)
    ax1.barh(range(len(sorted_df)), sorted_df[acc_col], color='#3498db', edgecolor='white')
    ax1.set_yticks(range(len(sorted_df)))
    ax1.set_yticklabels(sorted_df.index, fontsize=8)
    ax1.set_title('测试准确率排名', fontsize=12, fontweight='bold')
    ax1.set_xlim(0.85, 1.02)
    for i, v in enumerate(sorted_df[acc_col]):
        ax1.text(v + 0.003, i, f'{v:.3f}', va='center', fontsize=8)

    # 中上: F1 得分对比
    ax2 = fig.add_subplot(2, 3, 2)
    f1_col = '测试F1值' if '测试F1值' in df.columns else acc_col
    sorted_f1 = df.sort_values(f1_col)
    ax2.barh(range(len(sorted_f1)), sorted_f1[f1_col], color='#2ecc71', edgecolor='white')
    ax2.set_yticks(range(len(sorted_f1)))
    ax2.set_yticklabels(sorted_f1.index, fontsize=8)
    ax2.set_title('测试 F1 值排名', fontsize=12, fontweight='bold')
    ax2.set_xlim(0.85, 1.02)

    # 右上: 训练时间
    ax3 = fig.add_subplot(2, 3, 3)
    time_df = df.sort_values('训练时间(s)')
    ax3.barh(range(len(time_df)), time_df['训练时间(s)'], color='#e67e22', edgecolor='white')
    ax3.set_yticks(range(len(time_df)))
    ax3.set_yticklabels(time_df.index, fontsize=8)
    ax3.set_title('训练耗时 (秒)', fontsize=12, fontweight='bold')

    # 左下: 指标雷达图
    ax4 = fig.add_subplot(2, 3, 4, projection='polar')
    radar_metrics = ['测试准确率', '测试精确率', '测试召回率', '测试F1值', '测试AUC']
    radar_avail = [m for m in radar_metrics if m in df.columns]
    angles = np.linspace(0, 2 * np.pi, len(radar_avail), endpoint=False).tolist()
    angles += angles[:1]
    for i, (name, row) in enumerate(df.iterrows()):
        values = [row[m] for m in radar_avail]
        values += values[:1]
        ax4.plot(angles, values, 'o-', linewidth=1.5, label=name, markersize=3)
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(radar_avail, fontsize=8)
    ax4.set_title('综合指标雷达图', fontsize=12, fontweight='bold', pad=20)
    ax4.set_ylim(0.8, 1.01)

    # 中下: AUC 对比
    ax5 = fig.add_subplot(2, 3, 5)
    auc_col = '测试AUC'
    if auc_col in df.columns:
        auc_sorted = df.sort_values(auc_col)
        ax5.barh(range(len(auc_sorted)), auc_sorted[auc_col], color='#9b59b6', edgecolor='white')
        ax5.set_yticks(range(len(auc_sorted)))
        ax5.set_yticklabels(auc_sorted.index, fontsize=8)
        ax5.set_title('测试 AUC 排名', fontsize=12, fontweight='bold')
        ax5.set_xlim(0.9, 1.02)

    # 右下: 泛化差距
    ax6 = fig.add_subplot(2, 3, 6)
    if '泛化差距' in df.columns:
        gap_sorted = df.sort_values('泛化差距', ascending=False)
        colors = ['#e74c3c' if v > 0.02 else '#2ecc71'
                  for v in gap_sorted['泛化差距']]
        ax6.barh(range(len(gap_sorted)), gap_sorted['泛化差距'], color=colors, edgecolor='white')
        ax6.set_yticks(range(len(gap_sorted)))
        ax6.set_yticklabels(gap_sorted.index, fontsize=8)
        ax6.set_title('泛化差距 (越小越好)', fontsize=12, fontweight='bold')
        ax6.axvline(x=0.01, color='gray', linestyle='--', alpha=0.5)

    fig.suptitle('乳腺癌分类模型综合评估面板', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_and_close(fig, '08_summary_dashboard.png')


# ============================================================
# 9. 模型预测置信度分布
# ============================================================
def plot_confidence_distribution(results: dict, y_test):
    """绘制各模型的预测置信度分布。"""
    valid = [(n, r) for n, r in results.items()
             if r.get('y_test_proba') is not None]
    if not valid:
        return

    n = len(valid)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.5))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (name, result) in enumerate(valid):
        ax = axes[i]
        proba = result['y_test_proba']
        # 兼容 sklearn (n, 2) 和 Keras (n, 1) 两种概率形状
        if proba.ndim == 2 and proba.shape[1] >= 2:
            pos_proba = proba[:, 1]
        elif proba.ndim == 2:
            pos_proba = proba[:, 0]
        else:
            pos_proba = proba

        for label_val, label_name, color in [(0, '恶性', '#e74c3c'), (1, '良性', '#2ecc71')]:
            mask = y_test == label_val
            ax.hist(pos_proba[mask], bins=20, alpha=0.6, color=color,
                    label=label_name, edgecolor='white')

        ax.set_title(name, fontsize=9)
        ax.set_xlabel('预测概率 (良性)', fontsize=8)
        ax.set_ylabel('频数', fontsize=8)
        ax.legend(fontsize=7)
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)

    for j in range(len(valid), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    save_and_close(fig, '09_confidence_distribution.png')


# ============================================================
# 统一直出所有可视化
# ============================================================
def generate_all_visualizations(X_train, y_train, X_test, y_test,
                                results: dict, df: pd.DataFrame,
                                feature_names: list = None):
    """
    生成全部可视化图表，保存至 outputs/figures/ 目录。

    Args:
        X_train, y_train, X_test, y_test: 数据。
        results: {名称: result_dict}。
        df: 评估指标 DataFrame。
        feature_names: 特征名称列表。
    """
    logger.info('=' * 50)
    logger.info('  生成可视化图表')
    logger.info('=' * 50)

    logger.info('[1/9] 数据分布...')
    plot_data_distribution(
        np.vstack([X_train, X_test]),
        np.hstack([y_train, y_test]),
        feature_names
    )

    logger.info('[2/9] 混淆矩阵...')
    plot_confusion_matrices(results, y_test)

    logger.info('[3/9] 性能对比...')
    plot_performance_comparison(df)

    logger.info('[4/9] ROC 曲线...')
    plot_roc_curves(results, y_test)

    logger.info('[5/9] 泛化差距分析...')
    plot_generalization_gap(df)

    logger.info('[6/9] PCA 可视化...')
    plot_pca_visualization(X_train, y_train)

    logger.info('[7/9] 特征重要性...')
    rf_result = results.get('随机森林 (RF)', None)
    if rf_result:
        plot_feature_importance(rf_result, feature_names)
    else:
        first = list(results.values())[0]
        plot_feature_importance(first, feature_names)

    logger.info('[8/9] 综合面板...')
    plot_summary_dashboard(df)

    logger.info('[9/9] 置信度分布...')
    plot_confidence_distribution(results, y_test)

    logger.info('全部图表已保存至: %s', OUTPUT_DIR)
