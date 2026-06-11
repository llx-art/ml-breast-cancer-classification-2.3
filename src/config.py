"""
config.py — 集中配置管理
=======================
所有硬编码常量、路径、模型超参数集中于此。
支持环境变量覆盖 (FLASK_PORT, LOG_LEVEL 等)。

使用方式:
    from src.config import config
    print(config.RANDOM_STATE)
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class Config:
    """全局配置数据类。"""

    # ============================================================
    # 项目路径
    # ============================================================
    PROJECT_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUTPUT_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs'
    ))
    MODELS_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'models'
    ))
    FIGURES_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'figures'
    ))
    LOGS_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'logs'
    ))

    # ============================================================
    # 随机种子与数据划分
    # ============================================================
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    STRATIFY: bool = True

    # ============================================================
    # 数据预处理默认值
    # ============================================================
    SCALER_TYPE: str = 'standard'       # 'standard' | 'minmax' | None
    USE_PCA: bool = False
    PCA_N_COMPONENTS: int = 15
    USE_POLY: bool = False
    POLY_DEGREE: int = 2
    USE_FEATURE_SELECTION: bool = False
    K_BEST: int = 15

    # ============================================================
    # 模型文件名
    # ============================================================
    MODELS_FILE: str = 'all_models.pkl'
    SCALER_FILE: str = 'scaler.pkl'
    METRICS_FILE: str = 'metrics.csv'
    METADATA_FILE: str = 'metadata.json'
    COMPARISON_FILE: str = 'comparison_table.csv'

    # ============================================================
    # 可视化
    # ============================================================
    FIGURE_DPI: int = 150
    FIGURE_FORMAT: str = 'png'
    ZH_FONTS: List[str] = field(default_factory=lambda: [
        'SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei',
        'Noto Sans CJK SC', 'Arial Unicode MS', 'PingFang SC'
    ])

    # ============================================================
    # Flask 服务
    # ============================================================
    FLASK_HOST: str = field(default_factory=lambda: os.environ.get('FLASK_HOST', '0.0.0.0'))
    FLASK_PORT: int = field(default_factory=lambda: int(os.environ.get('FLASK_PORT', '5000')))
    FLASK_DEBUG: bool = field(default_factory=lambda: os.environ.get('FLASK_DEBUG', 'true').lower() != 'false')

    # ============================================================
    # 日志
    # ============================================================
    LOG_LEVEL: str = field(default_factory=lambda: os.environ.get('LOG_LEVEL', 'INFO'))
    LOG_FILE: str = 'app.log'

    # ============================================================
    # DNN 训练
    # ============================================================
    DNN_EPOCHS: int = 100
    DNN_BATCH_SIZE: int = 32
    DNN_EARLY_STOPPING_PATIENCE: int = 15
    DNN_REDUCE_LR_PATIENCE: int = 5
    DNN_VALIDATION_SPLIT: float = 0.1

    # ============================================================
    # 模型超参数默认值
    # ============================================================
    LR_MAX_ITER: int = 2000
    LR_C: float = 1.0

    KNN_N_NEIGHBORS: int = 5
    KNN_WEIGHTS: str = 'distance'

    SVM_KERNEL: str = 'rbf'
    SVM_C: float = 1.0

    RF_N_ESTIMATORS: int = 100
    RF_MAX_DEPTH: int = 10
    RF_MIN_SAMPLES_SPLIT: int = 5

    GBDT_N_ESTIMATORS: int = 100
    GBDT_LEARNING_RATE: float = 0.1
    GBDT_MAX_DEPTH: int = 3

    XGB_N_ESTIMATORS: int = 100
    XGB_LEARNING_RATE: float = 0.1
    XGB_MAX_DEPTH: int = 4

    LGB_N_ESTIMATORS: int = 100
    LGB_LEARNING_RATE: float = 0.1
    LGB_MAX_DEPTH: int = 4

    MLP_HIDDEN_LAYERS: tuple = (64, 32, 16)
    MLP_ALPHA: float = 0.001
    MLP_MAX_ITER: int = 500

    DNN_ARCHITECTURE: List[int] = field(default_factory=lambda: [128, 64, 32])
    DNN_DROPOUT_RATES: List[float] = field(default_factory=lambda: [0.3, 0.3, 0.2])
    DNN_L2_REG: float = 0.001
    DNN_LEARNING_RATE: float = 0.001

    # ============================================================
    # GridSearchCV
    # ============================================================
    GRIDSEARCH_CV: int = 5
    GRIDSEARCH_SCORING: str = 'accuracy'

    # ============================================================
    # 特征元信息
    # ============================================================
    FEATURE_NAMES_CN: List[str] = field(default_factory=lambda: [
        '平均半径', '平均纹理', '平均周长', '平均面积', '平均平滑度',
        '平均致密度', '平均凹度', '平均凹点', '平均对称性', '平均分形维数',
        '半径标准误', '纹理标准误', '周长标准误', '面积标准误', '平滑度标准误',
        '致密度标准误', '凹度标准误', '凹点标准误', '对称性标准误', '分形维数标准误',
        '最差半径', '最差纹理', '最差周长', '最差面积', '最差平滑度',
        '最差致密度', '最差凹度', '最差凹点', '最差对称性', '最差分形维数'
    ])

    FEATURE_GROUPS: Dict[str, List[int]] = field(default_factory=lambda: {
        '均值特征 (Mean)': list(range(0, 10)),
        '标准误特征 (SE)': list(range(10, 20)),
        '最差值特征 (Worst)': list(range(20, 30)),
    })

    TARGET_NAMES: List[str] = field(default_factory=lambda: ['恶性 (Malignant)', '良性 (Benign)'])
    TARGET_NAMES_SHORT: List[str] = field(default_factory=lambda: ['恶性', '良性'])

    N_FEATURES: int = 30
    N_SAMPLES: int = 569

    # ============================================================
    # 指标列名（用于选列和展示）
    # ============================================================
    METRIC_COLS_DISPLAY: List[str] = field(default_factory=lambda: [
        '测试准确率', '测试精确率', '测试召回率', '测试F1值', '测试AUC', '训练时间(s)'
    ])

    METRIC_COLS_DETAIL: List[str] = field(default_factory=lambda: [
        '测试准确率', '测试精确率', '测试召回率', '测试F1值', '测试AUC',
        '测试MCC', '训练时间(s)', '泛化差距'
    ])

    def ensure_dirs(self) -> None:
        """确保所有输出目录存在。"""
        for d in [self.OUTPUT_DIR, self.MODELS_DIR, self.FIGURES_DIR, self.LOGS_DIR]:
            os.makedirs(d, exist_ok=True)

    @property
    def models_path(self) -> str:
        return os.path.join(self.MODELS_DIR, self.MODELS_FILE)

    @property
    def scaler_path(self) -> str:
        return os.path.join(self.MODELS_DIR, self.SCALER_FILE)

    @property
    def metrics_path(self) -> str:
        return os.path.join(self.MODELS_DIR, self.METRICS_FILE)

    @property
    def metadata_path(self) -> str:
        return os.path.join(self.MODELS_DIR, self.METADATA_FILE)

    @property
    def log_path(self) -> str:
        return os.path.join(self.LOGS_DIR, self.LOG_FILE)


# 全局单例
config = Config()
