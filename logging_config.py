"""
日志配置模块
"""
import os
import logging
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler

# 日志目录
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

# 日志格式
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

def setup_logger(name, level=logging.INFO, log_to_file=True):
    """
    设置日志记录器
    
    Args:
        name: 日志记录器名称
        level: 日志级别
        log_to_file: 是否记录到文件
    
    Returns:
        logging.Logger: 配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 避免重复添加处理器
    if logger.handlers:
        return logger
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    if log_to_file:
        # 文件处理器 - 按大小轮转
        file_path = os.path.join(LOG_DIR, f'{name}.log')
        file_handler = RotatingFileHandler(
            file_path,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        # 错误日志单独记录
        error_file_path = os.path.join(LOG_DIR, f'{name}_error.log')
        error_handler = RotatingFileHandler(
            error_file_path,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(file_formatter)
        logger.addHandler(error_handler)
    
    return logger

# 预配置的日志记录器
def get_django_logger():
    """获取Django日志记录器"""
    return setup_logger('django', log_to_file=True)

def get_celery_logger():
    """获取Celery日志记录器"""
    return setup_logger('celery', log_to_file=True)

def get_app_logger():
    """获取应用日志记录器"""
    return setup_logger('app', log_to_file=True)

def get_api_logger():
    """获取API日志记录器"""
    return setup_logger('api', log_to_file=True)

def get_vector_logger():
    """获取向量数据库日志记录器"""
    return setup_logger('vector', log_to_file=True)

# 示例使用
if __name__ == '__main__':
    logger = get_app_logger()
    logger.info('日志配置测试')
    logger.error('这是一个错误示例')