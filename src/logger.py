"""
logger.py — 日志系统
====================
封装 Python logging 模块，提供统一的日志接口。
同时输出到控制台和文件 (outputs/logs/app.log)。

使用方式:
    from src.logger import get_logger
    logger = get_logger(__name__)
    logger.info('消息')
    logger.warning('警告')
    logger.error('错误', exc_info=True)
"""

import logging
import sys
from typing import Optional

_initialized: bool = False
_log_level: int = logging.INFO


def setup_logging(
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    force: bool = False,
) -> None:
    """初始化全局日志系统（仅执行一次，除非 force=True）。

    Args:
        log_file: 日志文件路径，None 则仅输出到控制台。
        level: 日志级别 (logging.DEBUG / INFO / WARNING / ERROR)。
        force: 强制重新初始化。
    """
    global _initialized, _log_level
    if _initialized and not force:
        return

    _log_level = level
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 清除已有的 handler（避免重复）
    root_logger.handlers.clear()

    # 日志格式
    fmt = logging.Formatter(
        '[%(asctime)s] [%(levelname)-7s] [%(name)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(fmt)
    root_logger.addHandler(console_handler)

    # 文件 handler
    if log_file:
        import os
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        root_logger.addHandler(file_handler)

    # 抑制第三方库的 DEBUG 日志
    for lib in ['matplotlib', 'PIL', 'urllib3', 'werkzeug']:
        logging.getLogger(lib).setLevel(logging.WARNING)

    _initialized = True


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的 logger。

    Args:
        name: 通常传 __name__。

    Returns:
        logging.Logger 实例。
    """
    if not _initialized:
        setup_logging()
    return logging.getLogger(name)


def set_level(level: int) -> None:
    """动态修改日志级别。"""
    global _log_level
    _log_level = level
    logging.getLogger().setLevel(level)
    for handler in logging.getLogger().handlers:
        handler.setLevel(level)
