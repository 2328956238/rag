"""
初始化Django以便在FastAPI中使用
"""
import os
import django
from pathlib import Path

# 设置Django设置模块
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'rag_project.settings')

# 添加项目根目录到Python路径
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in os.environ.get('PYTHONPATH', ''):
    os.environ['PYTHONPATH'] = str(BASE_DIR) + ':' + os.environ.get('PYTHONPATH', '')

# 初始化Django
django.setup()

print("✓ Django已初始化")