"""
app.py — 乳腺癌分类预测 Web 服务 (v2.0)
==========================================
Flask 后端 API，提供:
  API 端点:
    GET  /api/health                 健康检查
    GET  /api/models                 获取所有模型及其指标
    GET  /api/models/compare         模型横向对比数据
    POST /api/predict                单样本预测
    POST /api/predict/batch          批量预测
    GET  /api/sample                 获取随机测试样本
    GET  /api/feature-names          特征名称列表（中英文）
    GET  /api/model/<name>/metrics   指定模型的详细指标
    GET  /api/visualizations         可视化图片列表

运行方式:
  python app.py
  浏览器访问 http://localhost:5000
"""

import os
import sys
import json
import pickle
import traceback
import time
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional

# 将项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

from src.config import config
from src.logger import setup_logging, get_logger
from src.api_utils import (
    safe_metric, validate_features, parse_request_features,
    api_success, api_error
)
from src.api_schemas import (
    validate_predict_request, validate_batch_predict_request,
    validate_model_name
)

# ============================================================
# 初始化
# ============================================================
config.ensure_dirs()
setup_logging(log_file=config.log_path)
logger = get_logger(__name__)

app = Flask(__name__, static_folder='frontend', static_url_path='')
CORS(app)

START_TIME = time.time()

# ============================================================
# 全局状态
# ============================================================
MODELS: dict = {}          # {模型名: 训练好的模型对象}
SCALER: Optional[StandardScaler] = None
METRICS_DF: Optional[pd.DataFrame] = None
FEATURE_NAMES: list = []


# ============================================================
# 模型加载 / 训练
# ============================================================
def load_or_train_models():
    """加载已保存的模型，若不存在则从头训练。"""
    global MODELS, SCALER, METRICS_DF, FEATURE_NAMES

    models_file = config.models_path
    scaler_file = config.scaler_path
    metrics_file = config.metrics_path

    if os.path.exists(models_file) and os.path.exists(scaler_file):
        logger.info('[加载] 从磁盘加载已训练模型...')
        with open(models_file, 'rb') as f:
            MODELS = pickle.load(f)
        with open(scaler_file, 'rb') as f:
            SCALER = pickle.load(f)
        if os.path.exists(metrics_file):
            METRICS_DF = pd.read_csv(metrics_file, index_col=0)

        data = load_breast_cancer()
        FEATURE_NAMES = data.feature_names.tolist()

        # 确保测试集 CSV 存在（老版本模型目录可能没有）
        test_set_file = os.path.join(config.MODELS_DIR, 'test_set.csv')
        if not os.path.exists(test_set_file):
            logger.info('  生成测试集文件（固定种子，与训练时划分一致）...')
            X_all, y_all = data.data, data.target
            _, X_te, _, y_te = train_test_split(
                X_all, y_all, test_size=config.TEST_SIZE,
                random_state=config.RANDOM_STATE, stratify=y_all
            )
            test_df = pd.DataFrame(X_te, columns=FEATURE_NAMES)
            test_df['target'] = y_te
            test_df.to_csv(test_set_file, index=False, encoding='utf-8-sig')

        logger.info('  已加载 %d 个模型', len(MODELS))
        return

    # 从头训练
    logger.info('[训练] 模型未找到，开始从头训练...')
    from src.data_loader import load_breast_cancer_data, split_data, preprocess_data
    from src.models import get_all_classifiers
    from src.trainer import train_all, train_dnn
    from src.evaluator import evaluate_all

    data = load_breast_cancer()
    FEATURE_NAMES = data.feature_names.tolist()

    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = split_data(X, y)

    SCALER = StandardScaler()
    X_train_s = SCALER.fit_transform(X_train)
    X_test_s = SCALER.transform(X_test)

    classifiers = get_all_classifiers()
    results = train_all(classifiers, X_train_s, y_train, X_test_s, y_test)

    # 训练 DNN
    dnn_result = train_dnn(
        X_train_s, y_train, X_test_s, y_test,
        epochs=50, verbose=False
    )
    if dnn_result:
        results['DNN (深度学习)'] = dnn_result

    MODELS = {name: r['model'] for name, r in results.items()
              if r.get('model') is not None}

    METRICS_DF = evaluate_all(results, y_train, y_test)

    # 保存
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(models_file, 'wb') as f:
        pickle.dump(MODELS, f)
    with open(scaler_file, 'wb') as f:
        pickle.dump(SCALER, f)
    METRICS_DF.to_csv(metrics_file, encoding='utf-8-sig')

    # 保存测试集，供前端随机样本 API 使用（避免抽样到训练集）
    test_set_file = os.path.join(config.MODELS_DIR, 'test_set.csv')
    test_df = pd.DataFrame(X_test, columns=FEATURE_NAMES)
    test_df['target'] = y_test
    test_df.to_csv(test_set_file, index=False, encoding='utf-8-sig')
    logger.info('  测试集已保存至 %s (%d 样本)', test_set_file, len(test_df))

    logger.info('  训练完成，共 %d 个模型已保存', len(MODELS))


# ============================================================
# 辅助函数
# ============================================================
def do_predict(model, features: np.ndarray) -> dict:
    """执行单个样本预测，返回预测结果字典。

    Args:
        model: 训练好的模型。
        features: shape (1, n_features) 的特征数组。

    Returns:
        dict: {prediction, label, confidence, probabilities}。
    """
    X_scaled = SCALER.transform(features)

    has_proba = hasattr(model, 'predict_proba') and callable(
        getattr(model, 'predict_proba', None)
    )

    if has_proba:
        prediction = int(model.predict(X_scaled)[0])
        proba = model.predict_proba(X_scaled)[0]
        confidence = float(max(proba))
    else:
        raw = model.predict(X_scaled, verbose=0)
        raw = np.array(raw).flatten()
        proba_val = float(raw[0])
        if proba_val >= 0.5:
            prediction = 1
            confidence = proba_val
        else:
            prediction = 0
            confidence = float(1 - proba_val)
        proba = np.array([1 - proba_val, proba_val])

    label = '良性 (Benign)' if prediction == 1 else '恶性 (Malignant)'

    return {
        'prediction': int(prediction),
        'label': label,
        'confidence': round(confidence, 4),
        'probabilities': {
            '恶性': round(float(proba[0]), 4),
            '良性': round(float(proba[1]), 4),
        }
    }


def build_model_entry(name: str) -> dict:
    """构建单个模型的信息条目（含指标）。

    Args:
        name: 模型名称。

    Returns:
        dict: {name, metrics...}。
    """
    entry = {'name': name}
    if METRICS_DF is not None and name in METRICS_DF.index:
        row = METRICS_DF.loc[name]
        for col in config.METRIC_COLS_DISPLAY:
            if col in row:
                entry[col] = safe_metric(row[col])
    return entry


# ============================================================
# API 路由
# ============================================================

# ---- 静态文件 ----
@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')


# ---- 健康检查 ----
@app.route('/api/health', methods=['GET'])
def health():
    """返回服务健康状态。"""
    uptime = time.time() - START_TIME
    return jsonify(api_success({
        'status': 'running',
        'models_loaded': len(MODELS),
        'features': len(FEATURE_NAMES),
        'uptime_seconds': round(uptime, 1),
        'version': '2.0.0',
    }))


# ---- 模型列表 ----
@app.route('/api/models', methods=['GET'])
def get_models():
    """获取所有可用模型及其指标。支持 ?sort=测试准确率&order=desc。"""
    sort_by = request.args.get('sort', None)
    order = request.args.get('order', 'desc')

    model_list = [build_model_entry(name) for name in MODELS.keys()]

    # 排序
    if sort_by and model_list and sort_by in model_list[0]:
        reverse = order == 'desc'
        model_list.sort(
            key=lambda m: (
                m.get(sort_by) is not None,
                m.get(sort_by) or 0
            ),
            reverse=reverse
        )

    return jsonify(api_success(
        {'models': model_list, 'total': len(model_list)}
    ))


# ---- 模型对比 ----
@app.route('/api/models/compare', methods=['GET'])
def compare_models():
    """返回所有模型的核心指标横向对比数据（供前端图表使用）。"""
    metrics = [
        '测试准确率', '测试精确率', '测试召回率', '测试F1值', '测试AUC', '训练时间(s)'
    ]
    comparison = {
        'models': [],
        'metrics': metrics,
    }
    for name in MODELS.keys():
        entry = {'name': name}
        if METRICS_DF is not None and name in METRICS_DF.index:
            row = METRICS_DF.loc[name]
            for col in metrics:
                if col in row:
                    entry[col] = safe_metric(row[col])
        comparison['models'].append(entry)

    return jsonify(api_success(comparison))


# ---- 单样本预测 ----
@app.route('/api/predict', methods=['POST'])
def predict():
    """
    接收特征数据并返回预测结果。

    请求体 (JSON):
      {
        "model": "随机森林 (RF)",
        "features": [14.2, 20.3, ...],   // 30 个特征值
        "show_details": true
      }

    也支持 CSV 文件上传和表单数据。
    """
    try:
        model_name = None

        # JSON 请求：先验证 schema
        if request.is_json:
            data = request.get_json()
            validated, err = validate_predict_request(data, len(FEATURE_NAMES))
            if err:
                msg, code = err
                return jsonify(api_error(msg, code)[0]), code
            model_name = validated['model']
            features = validate_features(validated['features'], FEATURE_NAMES)
        else:
            # 文件上传 / 表单
            model_name = (
                request.form.get('model', '') or
                (request.get_json() or {}).get('model', '')
            )
            features = parse_request_features(request, FEATURE_NAMES)

        # 验证模型
        _, err = validate_model_name(model_name, list(MODELS.keys()))
        if err:
            msg, code = err
            return jsonify(api_error(msg, code)[0]), code

        model = MODELS[model_name]
        pred_result = do_predict(model, features)

        result = {
            **pred_result,
            'model': model_name,
            'sample_index': 0,
        }

        # 附赠模型指标
        if METRICS_DF is not None and model_name in METRICS_DF.index:
            row = METRICS_DF.loc[model_name]
            result['model_metrics'] = {}
            for col in config.METRIC_COLS_DETAIL:
                if col in row:
                    result['model_metrics'][col] = safe_metric(row[col])

        return jsonify(api_success(result))

    except ValueError as e:
        return jsonify(api_error(str(e), 400)[0]), 400
    except Exception as e:
        logger.error('预测失败: %s', traceback.format_exc())
        return jsonify(api_error(f'服务器内部错误: {str(e)}', 500)[0]), 500


# ---- 批量预测 ----
@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """
    批量预测。

    请求体 (JSON):
      {
        "model": "随机森林 (RF)",
        "samples": [[14.2, ...], [15.1, ...]]   // 多个样本的特征列表
      }
    """
    try:
        if not request.is_json:
            return jsonify(api_error('批量预测仅支持 JSON 格式', 400)[0]), 400

        data = request.get_json()
        validated, err = validate_batch_predict_request(data)
        if err:
            msg, code = err
            return jsonify(api_error(msg, code)[0]), code

        model_name = validated['model']
        _, err2 = validate_model_name(model_name, list(MODELS.keys()))
        if err2:
            msg2, code2 = err2
            return jsonify(api_error(msg2, code2)[0]), code2

        model = MODELS[model_name]
        results = []
        for sample in validated['samples']:
            features = validate_features(sample, FEATURE_NAMES)
            pred = do_predict(model, features)
            results.append(pred)

        return jsonify(api_success({
            'model': model_name,
            'total': len(results),
            'results': results,
            'summary': {
                '良性': sum(1 for r in results if r['prediction'] == 1),
                '恶性': sum(1 for r in results if r['prediction'] == 0),
            }
        }))

    except ValueError as e:
        return jsonify(api_error(str(e), 400)[0]), 400
    except Exception as e:
        logger.error('批量预测失败: %s', traceback.format_exc())
        return jsonify(api_error(f'服务器内部错误: {str(e)}', 500)[0]), 500


# ---- 随机样本 ----
@app.route('/api/sample', methods=['GET'])
def get_sample():
    """返回随机测试集样本（模型未见过，预测更真实）。支持 ?n=3 返回多个。"""
    try:
        n = request.args.get('n', 1, type=int)
        n = max(1, min(n, 50))  # 限制 1-50

        # 优先从测试集 CSV 抽取（确保模型未见过）
        test_set_file = os.path.join(config.MODELS_DIR, 'test_set.csv')
        if os.path.exists(test_set_file):
            test_df = pd.read_csv(test_set_file)
            indices = np.random.choice(len(test_df), size=min(n, len(test_df)),
                                       replace=False)
            feature_cols = [c for c in test_df.columns if c != 'target']
            samples = []
            for idx in indices:
                row = test_df.iloc[int(idx)]
                label = int(row['target'])
                samples.append({
                    'index': int(idx),
                    'feature_names': feature_cols,  # 保证顺序正确
                    'feature_values': [round(float(row[name]), 4) for name in feature_cols],
                    'true_label': label,
                    'true_label_name': '良性 (Benign)' if label == 1 else '恶性 (Malignant)',
                    'source': '测试集 (模型未见过)',
                })
        else:
            # 兜底：从全量数据集抽取
            data = load_breast_cancer()
            indices = np.random.choice(len(data.data), size=n, replace=False)
            samples = []
            for idx in indices:
                sample = data.data[idx].tolist()
                label = int(data.target[idx])
                samples.append({
                    'index': int(idx),
                    'feature_names': data.feature_names.tolist(),
                    'feature_values': [round(val, 4) for val in sample],
                    'true_label': label,
                    'true_label_name': '良性 (Benign)' if label == 1 else '恶性 (Malignant)',
                    'source': '全量数据集',
                })

        if n == 1:
            return jsonify(api_success(samples[0]))
        return jsonify(api_success({'samples': samples, 'total': len(samples)}))

    except Exception as e:
        return jsonify(api_error(str(e), 500)[0]), 500


# ---- 特征名称 ----
@app.route('/api/feature-names', methods=['GET'])
def get_feature_names():
    """获取特征名称列表（含中文对照）。"""
    from src.data_loader import FEATURE_NAMES_CN
    data = load_breast_cancer()
    return jsonify(api_success({
        'en': data.feature_names.tolist(),
        'cn': FEATURE_NAMES_CN,
        'groups': config.FEATURE_GROUPS,
    }))


# ---- 模型详细指标 ----
@app.route('/api/model/<name>/metrics', methods=['GET'])
def get_model_metrics(name: str):
    """获取指定模型的完整评估指标。"""
    if name not in MODELS:
        return jsonify(api_error(
            f'模型 "{name}" 不存在',
            404,
            available=list(MODELS.keys())
        )[0]), 404

    if METRICS_DF is not None and name in METRICS_DF.index:
        row = METRICS_DF.loc[name]
        metrics = {}
        for col in row.index:
            if '混淆矩阵' not in col:
                metrics[col] = safe_metric(row[col])
        return jsonify(api_success({
            'name': name,
            'metrics': metrics,
        }))

    return jsonify(api_error(f'模型 "{name}" 暂无指标数据', 404)[0]), 404


# ---- 可视化列表 ----
@app.route('/api/visualizations', methods=['GET'])
def list_visualizations():
    """返回已生成的可视化图片列表（路径和 base64）。"""
    import base64
    figures_dir = config.FIGURES_DIR
    files = []
    if os.path.exists(figures_dir):
        for fname in sorted(os.listdir(figures_dir)):
            if fname.endswith(('.png', '.jpg', '.svg')):
                fpath = os.path.join(figures_dir, fname)
                with open(fpath, 'rb') as f:
                    b64 = base64.b64encode(f.read()).decode('utf-8')
                files.append({
                    'filename': fname,
                    'base64': f'data:image/png;base64,{b64}',
                })

    return jsonify(api_success({
        'count': len(files),
        'images': files,
    }))


# ---- 404 处理 ----
@app.errorhandler(404)
def not_found(e):
    return jsonify(api_error('接口不存在', 404)), 404


# ============================================================
# 启动
# ============================================================
if __name__ == '__main__':
    print('=' * 60)
    print('  乳腺癌分类预测 Web 服务 v2.0')
    print('  威斯康辛州乳腺癌良/恶性肿瘤二分类')
    print('=' * 60)

    load_or_train_models()

    print(f'\n  服务启动: http://localhost:{config.FLASK_PORT}')
    print(f'  健康检查: http://localhost:{config.FLASK_PORT}/api/health')
    print(f'  API 文档: http://localhost:{config.FLASK_PORT}/api/models')
    print('=' * 60)

    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )
