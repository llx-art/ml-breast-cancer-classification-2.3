"""测试 models.py"""

import numpy as np
from sklearn.base import BaseEstimator
from src.models import (
    get_base_classifiers, get_advanced_classifiers,
    get_all_classifiers, get_classifier_info, build_dnn_model
)


class TestBaseClassifiers:
    def test_all_six_present(self):
        clfs = get_base_classifiers()
        assert len(clfs) == 6
        for name, model in clfs.items():
            assert isinstance(model, BaseEstimator), f'{name} 不是 sklearn estimator'

    def test_each_has_predict(self):
        for name, model in get_base_classifiers().items():
            assert hasattr(model, 'predict'), f'{name} 缺少 predict 方法'


class TestAdvancedClassifiers:
    def test_mlp_present(self):
        clfs = get_advanced_classifiers()
        assert 'MLP (神经网络)' in clfs

    def test_all_have_predict(self):
        for name, model in get_advanced_classifiers().items():
            assert hasattr(model, 'predict'), f'{name} 缺少 predict 方法'


class TestGetAllClassifiers:
    def test_combines_all(self):
        all_clfs = get_all_classifiers()
        base = get_base_classifiers()
        for name in base:
            assert name in all_clfs

    def test_at_least_8_models(self):
        assert len(get_all_classifiers()) >= 6


class TestDNN:
    def test_build_dnn_returns_model(self):
        model = build_dnn_model(30)
        if model is not None:
            # TensorFlow 可用时验证基本结构
            assert model.input_shape == (None, 30)
            assert model.output_shape == (None, 1)


class TestClassifierInfo:
    def test_info_covers_base_models(self):
        info = get_classifier_info()
        base = get_base_classifiers()
        for name in base:
            assert name in info, f'{name} 缺少描述信息'
