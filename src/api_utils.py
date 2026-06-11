"""
api_utils.py — API 工具函数
============================
Flask 视图函数共用的辅助逻辑:
  - safe_metric(): 安全转换 NaN/Inf 为 None (JSON null)
  - validate_features(): 验证并标准化输入特征
  - parse_request_features(): 统一的请求特征解析
  - api_success() / api_error(): 统一 JSON 响应格式
"""

import math
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional, Union, List, Dict, Any, Tuple


def safe_metric(val, digits: int = 4) -> Optional[float]:
    """安全转换指标值，将 NaN/Inf 转为 None（在 JSON 中序列化为 null）。

    Args:
        val: 指标值。
        digits: 保留小数位数。

    Returns:
        格式化后的浮点数，或 None。
    """
    if val is None:
        return None
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, digits)
    except (ValueError, TypeError):
        return None


def validate_features(data: Union[list, dict], feature_names: List[str]) -> np.ndarray:
    """验证并转换输入特征为 2D numpy 数组。

    Args:
        data: 特征数据（list 或 dict）。
        feature_names: 期望的特征名称列表。

    Returns:
        shape 为 (1, n_features) 的 float64 数组。

    Raises:
        ValueError: 特征格式或维度无效。
    """
    if isinstance(data, list):
        features = np.array(data, dtype=np.float64)
    elif isinstance(data, dict):
        features = np.array(
            [data.get(n, 0.0) for n in feature_names], dtype=np.float64
        )
    else:
        raise ValueError(f'特征数据格式无效，需要 list 或 dict，收到 {type(data).__name__}')

    if features.ndim == 1:
        features = features.reshape(1, -1)
    if features.shape[1] != len(feature_names):
        raise ValueError(
            f'特征维度应为 {len(feature_names)}，收到 {features.shape[1]}'
        )

    return features


def parse_request_features(request, feature_names: List[str]) -> np.ndarray:
    """从 Flask request 中解析特征数据（支持 JSON/表单/文件上传）。

    Args:
        request: Flask request 对象。
        feature_names: 期望的特征名称列表。

    Returns:
        2D numpy 特征数组，shape (n_samples, n_features)。

    Raises:
        ValueError: 无法解析有效特征。
    """
    # JSON 请求
    if request.is_json:
        data = request.get_json()
        features_data = data.get('features', data)
        return validate_features(features_data, feature_names)

    # 文件上传 (CSV)
    if request.files and 'file' in request.files:
        file = request.files['file']
        df = pd.read_csv(file)
        if df.shape[0] == 0:
            raise ValueError('CSV 文件为空')

        # 尝试匹配列名
        col_match = [c for c in feature_names if c in df.columns]
        if len(col_match) >= 10:
            features = df[col_match].values.astype(np.float64)
        else:
            features = df.values[:, :len(feature_names)].astype(np.float64)

        if features.ndim == 1:
            features = features.reshape(1, -1)
        return features

    # 表单数据（手动输入特征值）
    if request.form:
        feat_values = []
        for i, name in enumerate(feature_names):
            val = request.form.get(name, request.form.get(f'f{i}', None))
            if val is not None:
                feat_values.append(float(val))
        if len(feat_values) == len(feature_names):
            return np.array(feat_values, dtype=np.float64).reshape(1, -1)
        raise ValueError(
            f'特征数量不足，需 {len(feature_names)} 个，收到 {len(feat_values)} 个'
        )

    raise ValueError('请求体为空或格式无效，请提供 JSON 数据、CSV 文件或表单数据')


def api_success(data: Any = None, **extra) -> Dict[str, Any]:
    """构建统一成功响应。

    Args:
        data: 响应数据体。
        **extra: 额外的顶层字段。

    Returns:
        标准化 JSON 响应 dict。
    """
    response = {
        'success': True,
        'timestamp': datetime.now().isoformat(),
    }
    if data is not None:
        response['data'] = data
    response.update(extra)
    return response


def api_error(message: str, code: int = 400, **extra) -> Tuple[Dict[str, Any], int]:
    """构建统一错误响应。

    Args:
        message: 错误消息。
        code: HTTP 状态码。
        **extra: 额外的顶层字段（如 available_models）。

    Returns:
        (response_dict, http_status_code) 元组，可直接由 Flask jsonify 返回。
    """
    response = {
        'success': False,
        'error': message,
        'code': code,
        'timestamp': datetime.now().isoformat(),
    }
    response.update(extra)
    return response, code
