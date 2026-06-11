"""测试 evaluator.py"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.api_utils import safe_metric
from src.evaluator import (
    evaluate_single, evaluate_all, build_comparison_table,
    get_top_models
)
from src.trainer import train_single, train_all
from src.models import get_base_classifiers


class TestSafeMetric:
    def test_normal_value(self):
        assert safe_metric(0.95678, 4) == 0.9568

    def test_nan_returns_none(self):
        assert safe_metric(float('nan')) is None

    def test_inf_returns_none(self):
        assert safe_metric(float('inf')) is None

    def test_none_returns_none(self):
        assert safe_metric(None) is None


class TestEvaluateSingle:
    def test_returns_all_keys(self, train_test_split_data):
        X_train, X_test, y_train, y_test = train_test_split_data
        model = LogisticRegression(max_iter=500, random_state=42)
        result = train_single(model, X_train, y_train, X_test, 'TestLR')
        metrics = evaluate_single(result, y_train, y_test)
        assert '测试准确率' in metrics
        assert '测试精确率' in metrics
        assert '训练时间(s)' in metrics

    def test_accuracy_in_range(self, train_test_split_data):
        X_train, X_test, y_train, y_test = train_test_split_data
        model = LogisticRegression(max_iter=500, random_state=42)
        result = train_single(model, X_train, y_train, X_test, 'TestLR')
        metrics = evaluate_single(result, y_train, y_test)
        assert 0.8 < metrics['测试准确率'] <= 1.0


class TestEvaluateAll:
    def test_returns_dataframe(self, train_test_split_data):
        X_train, X_test, y_train, y_test = train_test_split_data
        clfs = dict(list(get_base_classifiers().items())[:3])
        results = train_all(clfs, X_train, y_train, X_test, y_test)
        df = evaluate_all(results, y_train, y_test)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert '测试准确率' in df.columns


class TestComparisonTable:
    def test_core_columns_present(self, train_test_split_data):
        X_train, X_test, y_train, y_test = train_test_split_data
        clfs = dict(list(get_base_classifiers().items())[:3])
        results = train_all(clfs, X_train, y_train, X_test, y_test)
        df = evaluate_all(results, y_train, y_test)
        comp = build_comparison_table(df)
        assert '测试准确率' in comp.columns


class TestGetTopModels:
    def test_returns_top_3(self, train_test_split_data):
        X_train, X_test, y_train, y_test = train_test_split_data
        clfs = dict(list(get_base_classifiers().items())[:4])
        results = train_all(clfs, X_train, y_train, X_test, y_test)
        df = evaluate_all(results, y_train, y_test)
        top = get_top_models(df, '测试准确率', top_n=2)
        assert len(top) == 2
