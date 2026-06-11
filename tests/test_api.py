"""测试 app.py Flask API（不启动服务器，直接测试视图函数）"""

import json
import pytest
import numpy as np
import app as app_module


@pytest.fixture
def client():
    """Flask 测试客户端。"""
    app_module.app.config['TESTING'] = True
    with app_module.app.test_client() as client:
        yield client


@pytest.fixture(autouse=True)
def ensure_models_loaded():
    """确保测试前模型已加载。"""
    if not app_module.MODELS:
        app_module.load_or_train_models()


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get('/api/health')
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['success'] is True
        assert 'models_loaded' in data['data']


class TestModelsEndpoint:
    def test_get_models(self, client):
        resp = client.get('/api/models')
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['success'] is True
        assert len(data['data']['models']) == len(app_module.MODELS)

    def test_models_have_no_nan(self, client):
        """验证关键测试：响应 JSON 中不含 NaN。"""
        resp = client.get('/api/models')
        raw = resp.get_data(as_text=True)
        # NaN 不是合法 JSON，如果出现则 json.loads 会报错
        # resp.get_json() 已经成功则证明没有 NaN
        assert 'NaN' not in raw

    def test_sort_by_accuracy(self, client):
        resp = client.get('/api/models?sort=测试准确率&order=desc')
        assert resp.status_code == 200
        data = resp.get_json()
        models = data['data']['models']
        if len(models) >= 2:
            accs = [m.get('测试准确率') for m in models if m.get('测试准确率') is not None]
            assert accs == sorted(accs, reverse=True)


class TestCompareEndpoint:
    def test_compare_returns_data(self, client):
        resp = client.get('/api/models/compare')
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['success'] is True
        assert 'models' in data['data']
        assert 'metrics' in data['data']


class TestPredictEndpoint:
    def test_predict_json(self, client, sample_features):
        # 取第一个模型名
        import json
        # 确保有模型可用
        first_model = list(app_module.MODELS.keys())[0] if app_module.MODELS else None
        if not first_model:
            pytest.skip('没有加载的模型')
        resp = client.post(
            '/api/predict',
            data=json.dumps({'model': first_model, 'features': sample_features}),
            content_type='application/json'
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['success'] is True
        assert 'prediction' in data['data']
        assert data['data']['prediction'] in (0, 1)

    def test_predict_invalid_model(self, client, sample_features):
        first_model = list(app_module.MODELS.keys())[0] if app_module.MODELS else None
        if not first_model:
            pytest.skip('没有加载的模型')
        resp = client.post(
            '/api/predict',
            data=json.dumps({'model': '不存在的模型', 'features': sample_features}),
            content_type='application/json'
        )
        assert resp.status_code == 404

    def test_predict_invalid_features(self, client):
        first_model = list(app_module.MODELS.keys())[0] if app_module.MODELS else None
        if not first_model:
            pytest.skip('没有加载的模型')
        resp = client.post(
            '/api/predict',
            data=json.dumps({'model': first_model, 'features': [1, 2, 3]}),
            content_type='application/json'
        )
        assert resp.status_code == 400


class TestSampleEndpoint:
    def test_get_sample(self, client):
        resp = client.get('/api/sample')
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['success'] is True
        assert 'feature_values' in data['data']
        assert 'feature_names' in data['data']
        assert len(data['data']['feature_values']) == 30

    def test_get_multiple_samples(self, client):
        resp = client.get('/api/sample?n=3')
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['data']['total'] == 3


class TestFeatureNamesEndpoint:
    def test_feature_names(self, client):
        resp = client.get('/api/feature-names')
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['success'] is True
        assert len(data['data']['en']) == 30
        assert len(data['data']['cn']) == 30


class TestBatchPredictEndpoint:
    def test_batch_predict(self, client, sample_features):
        first_model = list(app_module.MODELS.keys())[0] if app_module.MODELS else None
        if not first_model:
            pytest.skip('没有加载的模型')
        resp = client.post(
            '/api/predict/batch',
            data=json.dumps({
                'model': first_model,
                'samples': [sample_features, sample_features]
            }),
            content_type='application/json'
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['success'] is True
        assert data['data']['total'] == 2
