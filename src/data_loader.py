"""
data_loader.py — 威斯康辛州乳腺癌数据集加载与预处理
=====================================================
使用 sklearn.datasets.load_breast_cancer（即 Kaggle 威斯康辛州乳腺癌数据集）
包含 569 个样本、30 个数值特征、2 个类别（恶性/良性）。

特征说明（30 个）:
  - mean radius, mean texture, mean perimeter, mean area, mean smoothness,
    mean compactness, mean concavity, mean concave points, mean symmetry,
    mean fractal dimension (10 个均值特征)
  - radius error, texture error, ... (10 个标准差特征)
  - worst radius, worst texture, ... (10 个最差值特征)

功能:
  - load_breast_cancer_data(): 加载原始数据
  - split_data(): 划分训练/测试集
  - preprocess_data(): 标准化 + 可选 PCA / 特征工程
  - get_feature_info(): 返回特征名称和中英文标签
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

from src.config import config
from src.logger import get_logger

logger = get_logger(__name__)

# 从配置导出中文名称（保持向后兼容）
FEATURE_NAMES_CN = config.FEATURE_NAMES_CN
FEATURE_GROUPS = config.FEATURE_GROUPS
TARGET_NAMES = config.TARGET_NAMES
TARGET_NAMES_SHORT = config.TARGET_NAMES_SHORT


def load_breast_cancer_data(as_frame: bool = True) -> tuple:
    """
    加载威斯康辛州乳腺癌数据集。

    Args:
        as_frame: 是否返回 pandas DataFrame。

    Returns:
        (X, y, feature_names) 元组:
        - X: 特征矩阵 (np.ndarray 或 pd.DataFrame)
        - y: 标签向量 (np.ndarray)，0=恶性, 1=良性
        - feature_names: 特征名称列表
    """
    data = load_breast_cancer()
    X = data.data
    y = data.target  # 0=恶性, 1=良性
    feature_names = data.feature_names.tolist()

    if as_frame:
        X = pd.DataFrame(X, columns=feature_names)

    n_malignant = int(np.sum(y == 0))
    n_benign = int(np.sum(y == 1))
    logger.info('威斯康辛州乳腺癌数据集加载完成')
    logger.info('  样本总数: %d | 特征数量: %d', X.shape[0], X.shape[1])
    logger.info('  类别分布: 恶性=%d, 良性=%d (恶性占比: %.1f%%)',
                n_malignant, n_benign, n_malignant / len(y) * 100)

    return X, y, feature_names


def split_data(X: np.ndarray, y: np.ndarray,
               test_size: float = None,
               stratify: bool = None,
               random_state: int = None) -> tuple:
    """
    划分训练集和测试集（分层抽样保持类别比例）。

    Args:
        X: 特征矩阵。
        y: 标签向量。
        test_size: 测试集比例，默认使用 config。
        stratify: 是否分层抽样。
        random_state: 随机种子。

    Returns:
        (X_train, X_test, y_train, y_test) 元组。
    """
    if test_size is None:
        test_size = config.TEST_SIZE
    if stratify is None:
        stratify = config.STRATIFY
    if random_state is None:
        random_state = config.RANDOM_STATE

    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=strat
    )
    logger.info('数据划分完成: test_size=%.1f, stratify=%s', test_size, stratify)
    logger.info('  训练集: %d 样本 | 测试集: %d 样本', X_train.shape[0], X_test.shape[0])
    return X_train, X_test, y_train, y_test


def preprocess_data(X_train: np.ndarray, X_test: np.ndarray,
                    scaler: str = None,
                    use_pca: bool = None,
                    n_components: int = None,
                    use_poly: bool = None,
                    poly_degree: int = None,
                    use_feature_selection: bool = None,
                    k_best: int = None) -> tuple:
    """
    数据预处理：标准化 + 可选降维 / 特征工程。

    Args:
        X_train: 训练集特征。
        X_test: 测试集特征。
        scaler: 'standard' | 'minmax' | None，默认使用 config。
        use_pca: 是否使用 PCA 降维。
        n_components: PCA 保留成分数。
        use_poly: 是否生成多项式特征。
        poly_degree: 多项式阶数。
        use_feature_selection: 是否使用特征选择。
        k_best: 保留的最佳特征数。

    Returns:
        (X_train_processed, X_test_processed) 元组。
    """
    if scaler is None:
        scaler = config.SCALER_TYPE
    if use_pca is None:
        use_pca = config.USE_PCA
    if n_components is None:
        n_components = config.PCA_N_COMPONENTS
    if use_poly is None:
        use_poly = config.USE_POLY
    if poly_degree is None:
        poly_degree = config.POLY_DEGREE
    if use_feature_selection is None:
        use_feature_selection = config.USE_FEATURE_SELECTION
    if k_best is None:
        k_best = config.K_BEST

    is_df = isinstance(X_train, pd.DataFrame)

    # Step 1: 标准化
    if scaler == 'standard':
        sc = StandardScaler()
    elif scaler == 'minmax':
        sc = MinMaxScaler()
    else:
        sc = None

    if sc is not None:
        if is_df:
            X_train = pd.DataFrame(
                sc.fit_transform(X_train),
                columns=X_train.columns, index=X_train.index
            )
            X_test = pd.DataFrame(
                sc.transform(X_test),
                columns=X_test.columns, index=X_test.index
            )
        else:
            X_train = sc.fit_transform(X_train)
            X_test = sc.transform(X_test)
        logger.info('[预处理] %s 标准化完成', scaler)

    # Step 2: 多项式特征（可选）
    if use_poly:
        poly = PolynomialFeatures(degree=poly_degree, include_bias=False)
        X_train = poly.fit_transform(X_train)
        X_test = poly.transform(X_test)
        logger.info('[预处理] 多项式特征 (degree=%d) → %d 维', poly_degree, X_train.shape[1])

    # Step 3: 特征选择（可选）
    if use_feature_selection:
        selector = SelectKBest(f_classif, k=k_best)
        X_train = selector.fit_transform(X_train, ...)  # y 需要在调用时传入
        logger.info('[预处理] 特征选择 (k=%d)', k_best)

    # Step 4: PCA 降维（可选）
    if use_pca:
        pca = PCA(n_components=n_components, random_state=config.RANDOM_STATE)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)
        explained = float(pca.explained_variance_ratio_.sum())
        logger.info('[预处理] PCA → %d 维 (解释方差: %.2f%%)', n_components, explained * 100)

    return X_train, X_test


def get_feature_info() -> dict:
    """返回特征元信息（中英文对照、分组）。

    Returns:
        dict: 包含 names_en, names_cn, groups, targets 等字段。
    """
    data = load_breast_cancer()
    return {
        'names_en': data.feature_names.tolist(),
        'names_cn': config.FEATURE_NAMES_CN,
        'groups': config.FEATURE_GROUPS,
        'targets': config.TARGET_NAMES,
        'targets_short': config.TARGET_NAMES_SHORT,
        'n_features': len(data.feature_names),
        'n_samples': len(data.data),
    }


# ============================================================
# 自测
# ============================================================
if __name__ == '__main__':
    from src.logger import setup_logging
    setup_logging(log_file=config.log_path)

    X, y, names = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_p, X_test_p = preprocess_data(X_train, X_test)
    logger.info('预处理后训练集形状: %s', X_train_p.shape)
    logger.info('预处理后测试集形状: %s', X_test_p.shape)
