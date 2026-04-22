#!/bin/bash
set -e

# 等待数据库就绪（如果使用PostgreSQL）
if [ "$DATABASE_URL" != "sqlite:///db.sqlite3" ]; then
  echo "Waiting for database..."
  # 提取数据库主机和端口
  host=$(echo $DATABASE_URL | sed -n 's/.*@\([^:]*\):.*/\1/p')
  port=$(echo $DATABASE_URL | sed -n 's/.*:\([0-9]*\)\/.*/\1/p')
  
  if [ -n "$host" ] && [ -n "$port" ]; then
    while ! nc -z $host $port; do
      sleep 0.5
    done
    echo "Database is ready!"
  fi
fi

# 运行数据库迁移
echo "Running database migrations..."
python manage.py migrate --noinput

# 收集静态文件
echo "Collecting static files..."
python manage.py collectstatic --noinput

# 创建超级用户（如果不存在）
echo "Creating superuser if needed..."
python manage.py shell -c "
import django
django.setup()
from django.contrib.auth import get_user_model
User = get_user_model()
if not User.objects.filter(username='admin').exists():
    User.objects.create_superuser('admin', 'admin@example.com', 'admin123')
    print('Superuser created: admin/admin123')
else:
    print('Superuser already exists')
"

# 执行传入的命令
exec "$@"