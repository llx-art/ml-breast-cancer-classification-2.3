"""
conftest.py — pytest 共享 fixtures
===================================
"""

import sys
import os
import pytest
import numpy as np

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.config import config


@pytest.fixture(scope='session')
def breast_cancer_data():
    """加载原始乳腺癌数据集。"""
    data = load_breast_cancer()
    return data


@pytest.fixture(scope='session')
def X_y():
    """返回 (X, y) 原始数据。"""
    data = load_breast_cancer()
    return data.data, data.target


@pytest.fixture(scope='session')
def feature_names():
    """返回特征名称列表。"""
    data = load_breast_cancer()
    return data.feature_names.tolist()


@pytest.fixture(scope='session')
def train_test_split_data():
    """返回划分并标准化后的训练/测试数据。"""
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test


@pytest.fixture
def sample_features():
    """返回一个有效样本的特征列表（30个特征值）。"""
    data = load_breast_cancer()
    return data.data[0].tolist()
