"""
main.py — 威斯康辛州乳腺癌良/恶性肿瘤分类实验
===============================================
问题 2.3: Kaggle 威斯康辛州乳腺癌数据集二分类任务

分类器列表:
  基础: 逻辑回归、KNN、SVM、随机森林、GBDT、朴素贝叶斯
  进阶: XGBoost、LightGBM、MLP神经网络、DNN深度学习
  优化: GridSearchCV超参数调优、Voting/Stacking集成

运行方式:
  python main.py               # 完整运行
  python main.py --quick       # 快速模式 (仅基础4模型)
  python main.py --no-viz      # 跳过可视化
  python main.py --no-dnn      # 跳过深度学习模型
"""

import argparse
import sys
import os
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import config
from src.logger import setup_logging, get_logger
from src.data_loader import (load_breast_cancer_data, split_data,
                              preprocess_data, get_feature_info,
                              FEATURE_NAMES_CN)
from src.models import (get_base_classifiers, get_advanced_classifiers,
                         get_all_classifiers, get_classifier_info)
from src.trainer import train_all, train_dnn, train_optimized
from src.evaluator import (evaluate_all, build_comparison_table,
                            print_classification_reports, get_top_models)
from src.visualizer import generate_all_visualizations

logger = get_logger(__name__)
OUTPUT_DIR = config.OUTPUT_DIR


def main():
    parser = argparse.ArgumentParser(
        description='威斯康辛州乳腺癌良/恶性肿瘤分类实验'
    )
    parser.add_argument('--quick', action='store_true',
                        help='快速模式：仅运行基础4模型')
    parser.add_argument('--no-viz', action='store_true',
                        help='跳过可视化图表生成')
    parser.add_argument('--no-dnn', action='store_true',
                        help='跳过深度学习模型训练')
    parser.add_argument('--no-optimize', action='store_true',
                        help='跳过超参数调优与集成')
    args = parser.parse_args()

    config.ensure_dirs()
    setup_logging(log_file=config.log_path)
    logger.info('=' * 60)
    logger.info('   威斯康辛州乳腺癌良/恶性肿瘤分类实验')
    logger.info('   问题 2.3 — Kaggle Breast Cancer Wisconsin')
    logger.info('=' * 60)

    # ============================================================
    # Step 1: 加载数据
    # ============================================================
    logger.info('── Step 1/6: 加载数据 ──')
    X, y, feature_names = load_breast_cancer_data(as_frame=True)
    info = get_feature_info()
    logger.info('  特征分组: %s', list(info['groups'].keys()))

    # ============================================================
    # Step 2: 划分 + 预处理
    # ============================================================
    logger.info('── Step 2/6: 数据划分与预处理 ──')
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_p, X_test_p = preprocess_data(
        X_train, X_test,
        scaler='standard',
        use_pca=False,
    )

    # ============================================================
    # Step 3: 定义分类器
    # ============================================================
    logger.info('── Step 3/6: 初始化分类器 ──')

    if args.quick:
        classifiers = get_base_classifiers()
        classifiers = dict(list(classifiers.items())[:4])
    else:
        classifiers = get_all_classifiers()

    clf_info = get_classifier_info()
    for name, model in classifiers.items():
        logger.info('  [OK] %s — %s', name, type(model).__name__)
        if name in clf_info:
            logger.info('       %s', clf_info[name])

    # ============================================================
    # Step 4: 训练
    # ============================================================
    logger.info('── Step 4/6: 训练所有模型 ──')
    results = train_all(classifiers, X_train_p, y_train, X_test_p, y_test)

    # DNN 深度学习模型
    if not args.quick and not args.no_dnn:
        logger.info('--- 训练深度神经网络 (TensorFlow/Keras) ---')
        dnn_result = train_dnn(X_train_p, y_train, X_test_p, y_test,
                               epochs=80, batch_size=16, verbose=True)
        if dnn_result:
            results['DNN (深度学习)'] = dnn_result

    # 优化模型
    if not args.quick and not args.no_optimize:
        optimized = train_optimized(results, X_train_p, y_train, X_test_p, y_test)
        results.update(optimized)

    # ============================================================
    # Step 5: 评估
    # ============================================================
    logger.info('── Step 5/6: 评估与分析 ──')

    df_metrics = evaluate_all(results, y_train, y_test)

    # 对比表
    comparison = build_comparison_table(df_metrics)
    logger.info('=' * 60)
    logger.info('  模型性能对比总表')
    logger.info('=' * 60)
    logger.info('\n' + comparison.to_string(float_format=lambda x: f'{x:.4f}'))

    # 详细分类报告
    print_classification_reports(results, y_test)

    # 保存 CSV
    config.ensure_dirs()
    csv_path = os.path.join(OUTPUT_DIR, config.COMPARISON_FILE)
    comparison.to_csv(csv_path, encoding='utf-8-sig')
    logger.info('对比表已保存至: %s', csv_path)

    detail_path = os.path.join(OUTPUT_DIR, 'detailed_metrics.csv')
    df_metrics.to_csv(detail_path, encoding='utf-8-sig')
    logger.info('详细指标已保存至: %s', detail_path)

    # ============================================================
    # Step 6: 可视化
    # ============================================================
    if not args.no_viz:
        logger.info('── Step 6/6: 生成可视化 ──')

        # 转换为 numpy 用于可视化
        X_tr = X_train_p.values if hasattr(X_train_p, 'values') else X_train_p
        X_te = X_test_p.values if hasattr(X_test_p, 'values') else X_test_p
        y_tr = y_train.values if hasattr(y_train, 'values') else y_train
        y_te = y_test.values if hasattr(y_test, 'values') else y_test

        generate_all_visualizations(
            X_tr, y_tr, X_te, y_te,
            results, df_metrics,
            feature_names=feature_names
        )

    # ============================================================
    # 结论
    # ============================================================
    logger.info('=' * 60)
    logger.info('  实验结论')
    logger.info('=' * 60)

    top3 = get_top_models(df_metrics, '测试准确率', top_n=3)
    logger.info('  >>> Top-3 模型 (准确率):')
    for i, name in enumerate(top3, 1):
        acc = df_metrics.loc[name, '测试准确率']
        f1 = df_metrics.loc[name, '测试F1值'] if '测试F1值' in df_metrics.columns else 'N/A'
        logger.info('      %d. %s: Acc=%.4f, F1=%s', i, name, acc, f1)

    if '训练时间(s)' in df_metrics.columns:
        fastest = df_metrics['训练时间(s)'].idxmin()
        logger.info('  >>> 最快训练: %s (%.2fs)', fastest,
                     df_metrics.loc[fastest, '训练时间(s)'])

    logger.info('  完整输出请查看: %s/', OUTPUT_DIR)
    logger.info('  启动前端界面: python app.py')
    logger.info('=' * 60)


if __name__ == '__main__':
    main()
