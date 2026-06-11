"""
model_manager.py — 模型持久化管理
===================================
统一管理模型的保存、加载、元数据录入。
支持版本追踪和模型信息查询。

使用方式:
    from src.model_manager import ModelManager
    mgr = ModelManager()
    mgr.save_all(models, scaler, metrics_df)
    data = mgr.load_all()
"""

import os
import json
import pickle
import time
from datetime import datetime
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd

from src.config import config
from src.logger import get_logger

logger = get_logger(__name__)


class ModelManager:
    """管理模型持久化，包括元数据追踪。"""

    def __init__(self, models_dir: Optional[str] = None):
        """
        Args:
            models_dir: 模型存储目录，默认使用 config.MODELS_DIR。
        """
        self.models_dir = models_dir or config.MODELS_DIR
        os.makedirs(self.models_dir, exist_ok=True)

    def models_exist(self) -> bool:
        """检查磁盘上是否存在已保存的模型。

        Returns:
            bool: 模型文件和标准化器文件是否都存在。
        """
        return (
            os.path.exists(config.models_path) and
            os.path.exists(config.scaler_path)
        )

    def save_all(self, models: dict, scaler, metrics_df: pd.DataFrame,
                 metadata_extra: Optional[dict] = None) -> None:
        """保存所有模型、标准化器和指标。

        Args:
            models: {模型名: 模型对象} 字典。
            scaler: StandardScaler 实例。
            metrics_df: 评估指标 DataFrame。
            metadata_extra: 额外的元数据字段。
        """
        os.makedirs(self.models_dir, exist_ok=True)

        # 保存模型
        with open(config.models_path, 'wb') as f:
            pickle.dump(models, f)

        # 保存标准化器
        with open(config.scaler_path, 'wb') as f:
            pickle.dump(scaler, f)

        # 保存指标 CSV
        metrics_df.to_csv(config.metrics_path, encoding='utf-8-sig')

        # 保存元数据
        metadata = self._build_metadata(models, metrics_df, metadata_extra)
        with open(config.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info('已保存 %d 个模型至 %s', len(models), self.models_dir)

    def load_all(self) -> Tuple[dict, Any, Optional[pd.DataFrame]]:
        """加载所有模型、标准化器和指标。

        Returns:
            (models_dict, scaler, metrics_df) 元组。

        Raises:
            FileNotFoundError: 模型文件不存在。
        """
        if not self.models_exist():
            raise FileNotFoundError(
                f'模型文件不存在: {config.models_path} 或 {config.scaler_path}'
            )

        with open(config.models_path, 'rb') as f:
            models = pickle.load(f)
        with open(config.scaler_path, 'rb') as f:
            scaler = pickle.load(f)

        metrics_df = None
        if os.path.exists(config.metrics_path):
            metrics_df = pd.read_csv(config.metrics_path, index_col=0)

        logger.info('已加载 %d 个模型', len(models))
        return models, scaler, metrics_df

    def load_metadata(self) -> Optional[dict]:
        """加载模型元数据。

        Returns:
            元数据 dict，或 None。
        """
        if os.path.exists(config.metadata_path):
            with open(config.metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def get_model_names(self) -> list:
        """获取已保存的模型名称列表。"""
        meta = self.load_metadata()
        if meta and 'models' in meta:
            return list(meta['models'].keys())
        return []

    def _build_metadata(self, models: dict, metrics_df: pd.DataFrame,
                        extra: Optional[dict] = None) -> dict:
        """构建元数据字典。

        Args:
            models: 模型字典。
            metrics_df: 指标 DataFrame。
            extra: 额外字段。

        Returns:
            元数据 dict。
        """
        metadata: Dict[str, Any] = {
            'version': '1.0.0',
            'trained_at': datetime.now().isoformat(),
            'dataset': 'breast_cancer_wisconsin',
            'n_samples': config.N_SAMPLES,
            'n_features': config.N_FEATURES,
            'models': {},
        }

        for name, model in models.items():
            model_info = {
                'type': f'{type(model).__module__}.{type(model).__name__}',
            }

            # 提取超参数
            if hasattr(model, 'get_params'):
                params = model.get_params()
                # 过滤掉大型对象（如 callbacks）
                filtered = {}
                for k, v in params.items():
                    if isinstance(v, (str, int, float, bool, type(None), list, tuple, dict)):
                        try:
                            json.dumps(v)  # 确保可序列化
                            filtered[k] = v
                        except (TypeError, OverflowError):
                            filtered[k] = str(v)
                model_info['hyperparams'] = filtered

            # 提取指标
            if name in metrics_df.index:
                row = metrics_df.loc[name]
                model_info['metrics'] = {
                    col: (round(float(row[col]), 4)
                          if not np.isnan(float(row[col])) else None)
                    for col in ['测试准确率', '测试精确率', '测试召回率',
                                '测试F1值', '测试AUC'] if col in row
                }

            metadata['models'][name] = model_info

        if extra:
            metadata.update(extra)

        return metadata


# 模块级便捷函数（向后兼容）
def save_all_models(models: dict, scaler, metrics_df: pd.DataFrame) -> None:
    """快速保存所有模型。"""
    ModelManager().save_all(models, scaler, metrics_df)


def load_all_models() -> Tuple[dict, Any, Optional[pd.DataFrame]]:
    """快速加载所有模型。"""
    return ModelManager().load_all()
