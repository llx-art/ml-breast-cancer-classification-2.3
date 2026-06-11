"""测试 data_loader.py"""

import numpy as np
from src.data_loader import (
    load_breast_cancer_data, split_data, preprocess_data,
    get_feature_info, FEATURE_NAMES_CN
)


class TestLoadData:
    def test_load_returns_correct_shapes(self):
        X, y, names = load_breast_cancer_data(as_frame=False)
        assert X.shape == (569, 30)
        assert y.shape == (569,)
        assert len(names) == 30

    def test_load_as_dataframe(self):
        X, y, names = load_breast_cancer_data(as_frame=True)
        assert hasattr(X, 'columns')
        assert list(X.columns) == names

    def test_class_distribution(self):
        X, y, _ = load_breast_cancer_data(as_frame=False)
        n_malignant = int(np.sum(y == 0))
        n_benign = int(np.sum(y == 1))
        assert n_malignant + n_benign == 569
        assert n_malignant == 212
        assert n_benign == 357


class TestSplitData:
    def test_split_shapes(self, X_y):
        X, y = X_y
        X_train, X_test, y_train, y_test = split_data(X, y)
        total = len(X)
        assert X_train.shape[0] + X_test.shape[0] == total
        assert X_train.shape[1] == 30
        assert X_test.shape[1] == 30

    def test_stratify_preserves_ratio(self, X_y):
        X, y = X_y
        X_train, X_test, y_train, y_test = split_data(X, y)
        orig_ratio = np.mean(y)
        train_ratio = np.mean(y_train)
        test_ratio = np.mean(y_test)
        # 分层抽样后比例应接近
        assert abs(train_ratio - orig_ratio) < 0.05
        assert abs(test_ratio - orig_ratio) < 0.05


class TestPreprocessData:
    def test_standard_scaler(self, train_test_split_data):
        X_train, X_test, _, _ = train_test_split_data
        # 已标准化，均值应接近 0
        X_tr, X_te = preprocess_data(X_train, X_test, scaler='standard')
        assert abs(X_tr.mean()) < 1e-6
        assert abs(X_tr.std() - 1.0) < 0.1

    def test_no_scaler(self, train_test_split_data):
        X_train, X_test, _, _ = train_test_split_data
        X_tr, X_te = preprocess_data(X_train, X_test, scaler=None)
        assert X_tr.shape == X_train.shape


class TestFeatureInfo:
    def test_get_feature_info(self):
        info = get_feature_info()
        assert info['n_features'] == 30
        assert info['n_samples'] == 569
        assert len(info['names_en']) == 30
        assert len(info['names_cn']) == 30

    def test_cn_names_match(self):
        assert len(FEATURE_NAMES_CN) == 30
