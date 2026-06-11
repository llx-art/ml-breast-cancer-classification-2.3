"""
api_schemas.py — 请求验证 Schema
=================================
为每个 API 端点定义期望的输入格式，提供 validate 函数。
验证失败返回 (error_message, http_status_code) 元组；
验证成功返回 (parsed_data, None)。
"""

from typing import Optional, Tuple, Dict, Any


def validate_predict_request(data: dict, n_features: int) -> Tuple[Optional[dict], Optional[Tuple[str, int]]]:
    """验证 POST /api/predict 请求体。

    Args:
        data: JSON 请求体字典。
        n_features: 期望的特征数量。

    Returns:
        (validated_dict, None) 或 (None, (error_msg, status_code))。
    """
    if not isinstance(data, dict):
        return None, ('请求体必须是 JSON 对象', 400)

    model = data.get('model', '')
    if not model or not isinstance(model, str):
        return None, ('缺少 model 参数（模型名称）', 400)

    features = data.get('features', None)
    if features is None:
        return None, ('缺少 features 参数（特征值列表）', 400)

    if isinstance(features, list):
        if len(features) < n_features:
            return None, (f'特征数量不足，需要 {n_features} 个，收到 {len(features)} 个', 400)
        features = features[:n_features]
    elif isinstance(features, dict):
        pass  # validate_features 会处理
    else:
        return None, (f'features 格式无效，需要 list 或 dict', 400)

    return {
        'model': model,
        'features': features,
        'show_details': data.get('show_details', True),
    }, None


def validate_batch_predict_request(data: dict) -> Tuple[Optional[dict], Optional[Tuple[str, int]]]:
    """验证 POST /api/predict/batch 请求体。

    Returns:
        (validated_dict, None) 或 (None, (error_msg, status_code))。
    """
    if not isinstance(data, dict):
        return None, ('请求体必须是 JSON 对象', 400)

    model = data.get('model', '')
    if not model:
        return None, ('缺少 model 参数', 400)

    samples = data.get('samples', None)
    if not samples or not isinstance(samples, list):
        return None, ('缺少 samples 参数（特征列表的列表）', 400)

    if len(samples) == 0:
        return None, ('samples 不能为空', 400)

    for i, s in enumerate(samples):
        if not isinstance(s, list):
            return None, (f'samples[{i}] 必须是列表', 400)

    return {
        'model': model,
        'samples': samples,
    }, None


def validate_model_name(name: str, available: list) -> Tuple[Optional[str], Optional[Tuple[str, int]]]:
    """验证模型名称是否有效。

    Returns:
        (model_name, None) 或 (None, (error_msg, status_code))。
    """
    if not name:
        return None, ('缺少模型名称', 400)
    if name not in available:
        return None, (f'模型 "{name}" 不存在。可用模型: {", ".join(available)}', 404)
    return name, None
