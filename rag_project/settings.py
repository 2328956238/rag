"""
Django settings for rag_project project.
"""

import environ
import os
from pathlib import Path
from datetime import timedelta

# 初始化django-environ
env = environ.Env(
    DEBUG=(bool, True),
    SECRET_KEY=(str, 'django-insecure-default-key-change-in-production'),
    ALLOWED_HOSTS=(list, []),
    DATABASE_URL=(str, 'sqlite:///db.sqlite3'),
    REDIS_URL=(str, 'redis://localhost:6379/0'),
    REDIS_PASSWORD=(str, None),
    OPENAI_API_KEY=(str, ''),
    OPENAI_BASE_URL=(str, ''),
    OPENAI_MODEL=(str, 'gpt-4o-mini'),
    EMBEDDING_MODEL=(str, 'text-embedding-3-small'),
    EMBEDDING_API_KEY=(str, ''),
    EMBEDDING_BASE_URL=(str, ''),
    VECTOR_STORE_TYPE=(str, 'chroma'),
    CHROMA_HOST=(str, 'localhost'),
    CHROMA_PORT=(int, 8000),
    MILVUS_HOST=(str, 'localhost'),
    MILVUS_PORT=(int, 19530),
    MILVUS_COLLECTION=(str, 'rag_knowledge'),
    WEAVIATE_HOST=(str, 'localhost'),
    WEAVIATE_PORT=(int, 8080),
    WEAVIATE_SCHEME=(str, 'http'),
)

# 从.env文件读取环境变量
environ.Env.read_env()

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = env('SECRET_KEY')
DEBUG = env('DEBUG')
ALLOWED_HOSTS = env.list('ALLOWED_HOSTS', default=['localhost', '127.0.0.1', '*'])

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'rest_framework',
    'corsheaders',
    'drf_spectacular',
    'rest_framework_simplejwt',
    'rag',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'corsheaders.middleware.CorsMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'rag_project.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'rag_project.wsgi.application'

DATABASES = {
    'default': env.db('DATABASE_URL', default='sqlite:///db.sqlite3'),
}

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

LANGUAGE_CODE = 'zh-hans'
TIME_ZONE = 'Asia/Shanghai'
USE_I18N = True
USE_TZ = True

STATIC_URL = 'static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'
STATICFILES_DIRS = [BASE_DIR / 'static']

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

# CORS
CORS_ALLOW_ALL_ORIGINS = True
CORS_ALLOW_CREDENTIALS = True

# REST Framework配置
REST_FRAMEWORK = {
    'DEFAULT_AUTHENTICATION_CLASSES': (
        'rest_framework_simplejwt.authentication.JWTAuthentication',
        'rest_framework.authentication.SessionAuthentication',
        'rest_framework.authentication.BasicAuthentication',
    ),
    'DEFAULT_PERMISSION_CLASSES': [
        'rest_framework.permissions.AllowAny',
    ],
    'DEFAULT_SCHEMA_CLASS': 'drf_spectacular.openapi.AutoSchema',
    'DEFAULT_PAGINATION_CLASS': 'rest_framework.pagination.PageNumberPagination',
    'PAGE_SIZE': 20,
}

# JWT配置
SIMPLE_JWT = {
    'ACCESS_TOKEN_LIFETIME': timedelta(hours=1),
    'REFRESH_TOKEN_LIFETIME': timedelta(days=7),
    'ROTATE_REFRESH_TOKENS': True,
    'BLACKLIST_AFTER_ROTATION': True,
    'ALGORITHM': 'HS256',
    'SIGNING_KEY': SECRET_KEY,
    'VERIFYING_KEY': None,
    'AUTH_HEADER_TYPES': ('Bearer',),
    'USER_ID_FIELD': 'id',
    'USER_ID_CLAIM': 'user_id',
}

# OpenAPI文档配置
SPECTACULAR_SETTINGS = {
    'TITLE': 'RAG智能知识库API',
    'DESCRIPTION': '基于LangChain+向量数据库的RAG系统API文档',
    'VERSION': '1.0.0',
    'SERVE_INCLUDE_SCHEMA': False,
    'SWAGGER_UI_SETTINGS': {
        'deepLinking': True,
        'persistAuthorization': True,
    },
}

# Redis缓存配置
CACHES = {
    'default': {
        'BACKEND': 'django_redis.cache.RedisCache',
        'LOCATION': env('REDIS_URL', default='redis://localhost:6379/0'),
        'OPTIONS': {
            'CLIENT_CLASS': 'django_redis.client.DefaultClient',
            'PASSWORD': env('REDIS_PASSWORD', default=None),
            'SOCKET_CONNECT_TIMEOUT': 5,
            'SOCKET_TIMEOUT': 5,
        },
        'KEY_PREFIX': 'rag',
    }
}

# Celery配置
CELERY_BROKER_URL = env('REDIS_URL', default='redis://localhost:6379/0')
CELERY_RESULT_BACKEND = env('REDIS_URL', default='redis://localhost:6379/0')
CELERY_ACCEPT_CONTENT = ['json']
CELERY_TASK_SERIALIZER = 'json'
CELERY_RESULT_SERIALIZER = 'json'
CELERY_TIMEZONE = TIME_ZONE

# 日志配置
LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'verbose': {
            'format': '{levelname} {asctime} {module} {process:d} {thread:d} {message}',
            'style': '{',
        },
        'simple': {
            'format': '{levelname} {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'level': 'INFO',
            'class': 'logging.StreamHandler',
            'formatter': 'simple',
        },
        'file': {
            'level': 'DEBUG',
            'class': 'logging.FileHandler',
            'filename': BASE_DIR / 'logs' / 'django.log',
            'formatter': 'verbose',
        },
        'celery_file': {
            'level': 'INFO',
            'class': 'logging.FileHandler',
            'filename': BASE_DIR / 'logs' / 'celery.log',
            'formatter': 'verbose',
        },
    },
    'loggers': {
        'django': {
            'handlers': ['console', 'file'],
            'level': 'INFO',
            'propagate': True,
        },
        'rag': {
            'handlers': ['console', 'file'],
            'level': 'DEBUG',
            'propagate': False,
        },
        'celery': {
            'handlers': ['console', 'celery_file'],
            'level': 'INFO',
            'propagate': False,
        },
    },
}

# ===== RAG特定配置 =====
OPENAI_API_KEY = env('OPENAI_API_KEY')
OPENAI_BASE_URL = env('OPENAI_BASE_URL', default='')
OPENAI_MODEL = env('OPENAI_MODEL')
EMBEDDING_MODEL = env('EMBEDDING_MODEL')
EMBEDDING_API_KEY = env('EMBEDDING_API_KEY', default='')
EMBEDDING_BASE_URL = env('EMBEDDING_BASE_URL', default='')
CHROMA_PERSIST_DIRECTORY = os.path.join(BASE_DIR, 'storage', 'chroma_db')
DOCUMENTS_STORAGE = os.path.join(BASE_DIR, 'storage', 'documents')
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# 向量数据库配置
VECTOR_STORE_TYPE = env('VECTOR_STORE_TYPE', default='chroma')
CHROMA_HOST = env('CHROMA_HOST', default='localhost')
CHROMA_PORT = env('CHROMA_PORT', default=8000)
FAISS_INDEX_PATH = os.path.join(BASE_DIR, 'storage', 'faiss_index')
# FAISS 高级配置（方向④：向量库性能调优）
FAISS_INDEX_TYPE = env('FAISS_INDEX_TYPE', default='ivfpq')       # flat | ivfpq
FAISS_NLIST = env.int('FAISS_NLIST', default=100)                 # IVF 聚类中心数
FAISS_NPROBE = env.int('FAISS_NPROBE', default=10)               # 搜索探访聚类数
FAISS_M = env.int('FAISS_M', default=64)                         # PQ 子量化器数
FAISS_REBUILD_THRESHOLD = env.int('FAISS_REBUILD_THRESHOLD', default=10000)
MILVUS_HOST = env('MILVUS_HOST', default='localhost')
MILVUS_PORT = env('MILVUS_PORT', default=19530)
MILVUS_COLLECTION = env('MILVUS_COLLECTION', default='rag_knowledge')
WEAVIATE_HOST = env('WEAVIATE_HOST', default='localhost')
WEAVIATE_PORT = env('WEAVIATE_PORT', default=8080)
WEAVIATE_SCHEME = env('WEAVIATE_SCHEME', default='http')

# 确保必要目录
os.makedirs(CHROMA_PERSIST_DIRECTORY, exist_ok=True)
os.makedirs(DOCUMENTS_STORAGE, exist_ok=True)
os.makedirs(BASE_DIR / 'logs', exist_ok=True)
os.makedirs(BASE_DIR / 'media', exist_ok=True)
os.makedirs(BASE_DIR / 'static', exist_ok=True)
