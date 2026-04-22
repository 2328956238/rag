# 使用官方Python运行时作为父镜像
FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DJANGO_SETTINGS_MODULE=rag_project.settings

# 安装系统依赖 - 使用中国镜像源加速
RUN set -eux; \
    # 替换sources.list.d/debian.sources中的镜像源
    sed -i 's|http://deb.debian.org/debian|http://mirrors.aliyun.com/debian|g' /etc/apt/sources.list.d/debian.sources; \
    sed -i 's|http://deb.debian.org/debian-security|http://mirrors.aliyun.com/debian-security|g' /etc/apt/sources.list.d/debian.sources; \
    # 更新包列表，设置超时和重试
    apt-get update -o Acquire::Timeout=10 -o Acquire::Retries=3 || apt-get update -o Acquire::Timeout=30; \
    # 安装最小必要依赖
    apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libpq-dev \
        curl \
        netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

# 安装Python依赖 - 使用中国镜像源加速
COPY requirements.txt .
RUN pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com && \
    pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

# 复制项目代码
COPY . .

# 创建必要的目录
RUN mkdir -p /app/storage/documents /app/storage/chroma_db /app/logs /app/staticfiles /app/media

# 创建并设置entrypoint脚本
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# 收集静态文件（在构建时执行以加速启动，但entrypoint中也会执行以确保最新）
RUN python manage.py collectstatic --noinput

# 暴露端口
EXPOSE 8000

# 设置entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]

# 默认启动Gunicorn（可以被docker-compose覆盖）
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "3", "rag_project.wsgi:application"]