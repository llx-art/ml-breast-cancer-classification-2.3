"""测试 trainer.py"""

import numpy as np
from src.models import get_base_classifiers
from src.trainer import train_single, train_all


class TestTrainSingle:
    def test_returns_correct_keys(self, train_test_split_data):
        X_train, X_test, y_train, y_test = train_test_split_data
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=500, random_state=42)
        result = train_single(model, X_train, y_train, X_test, 'TestLR')
        assert result['name'] == 'TestLR'
        assert 'model' in result
        assert 'train_time' in result
        assert 'y_train_pred' in result
        assert 'y_test_pred' in result
        assert result['train_time'] > 0

    def test_prediction_shape(self, train_test_split_data):
        X_train, X_test, y_train, y_test = train_test_split_data
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=500, random_state=42)
        result = train_single(model, X_train, y_train, X_test, 'TestLR')
        assert result['y_train_pred'].shape == y_train.shape
        assert result['y_test_pred'].shape == y_test.shape


class TestTrainAll:
    def test_all_trained(self, train_test_split_data):
        X_train, X_test, y_train, y_test = train_test_split_data
        # 仅用前 3 个快速模型
        clfs = dict(list(get_base_classifiers().items())[:3])
        results = train_all(clfs, X_train, y_train, X_test, y_test)
        assert len(results) == 3
        for name, r in results.items():
            assert r['y_test_pred'] is not None
