# Docker 部署指南

本文档介绍如何使用 Docker Compose 部署 RAG 项目。

## 快速开始

1. **复制环境变量文件**
   ```bash
   cp .env.docker .env
   ```
   编辑 `.env` 文件，设置您的 OpenAI API 密钥和其他配置。

2. **启动所有服务**
   ```bash
   docker-compose up -d
   ```

3. **查看服务状态**
   ```bash
   docker-compose ps
   ```

4. **查看日志**
   ```bash
   # 查看所有服务日志
   docker-compose logs -f
   
   # 查看特定服务日志
   docker-compose logs -f web
   docker-compose logs -f celery_worker
   ```

5. **停止服务**
   ```bash
   docker-compose down
   ```

## 服务说明

| 服务 | 端口 | 说明 |
|------|------|------|
| web | 8000 | Django Web 应用 (Gunicorn) |
| postgres | 5432 | PostgreSQL 数据库 |
| redis | 6379 | Redis 缓存和消息队列 |
| chromadb | 8001 | ChromaDB 向量数据库 |
| celery_worker | - | Celery 工作进程 |
| celery_beat | - | Celery 定时任务调度器 |

## 环境变量配置

主要环境变量在 `.env.docker` 文件中定义，包括：

- `DATABASE_URL`: PostgreSQL 数据库连接字符串
- `REDIS_URL`: Redis 连接字符串
- `CHROMA_HOST`, `CHROMA_PORT`: ChromaDB 连接信息
- `OPENAI_API_KEY`: OpenAI API 密钥
- `CELERY_BROKER_URL`: Celery 消息代理 URL

## 数据持久化

Docker Compose 配置了以下数据卷：

- `postgres_data`: PostgreSQL 数据库数据
- `redis_data`: Redis 数据
- `chroma_data`: ChromaDB 向量数据
- 本地目录映射：
  - `./storage` → `/app/storage` (文档和向量存储)
  - `./media` → `/app/media` (用户上传文件)
  - `./staticfiles` → `/app/staticfiles` (静态文件)
  - `./logs` → `/app/logs` (应用日志)

## 健康检查

所有服务都配置了健康检查，确保服务正常启动后才依赖其他服务。

## 初始化流程

1. **数据库初始化**: PostgreSQL 启动时会执行 `init.sql` 创建扩展
2. **应用初始化**: Web 容器启动时 `entrypoint.sh` 会：
   - 等待数据库就绪
   - 运行数据库迁移
   - 收集静态文件
   - 创建默认超级用户 (admin/admin123)

## 管理命令

### 创建超级用户
```bash
docker-compose exec web python manage.py createsuperuser
```

### 运行数据库迁移
```bash
docker-compose exec web python manage.py migrate
```

### 查看 Celery 任务队列
```bash
docker-compose exec celery_worker celery -A rag_project status
```

### 进入容器
```bash
docker-compose exec web bash
```

## 生产环境部署建议

1. **修改默认密码**: 修改 `.env` 中的默认密码
2. **启用 HTTPS**: 配置 Nginx 反向代理并启用 SSL
3. **调整资源限制**: 根据需求调整 Docker 资源限制
4. **监控和日志**: 配置日志轮转和监控
5. **备份策略**: 定期备份数据库和向量存储

## 故障排除

### 服务启动失败
检查日志：`docker-compose logs [服务名]`

### 数据库连接问题
确保 PostgreSQL 健康检查通过，检查网络连接。

### ChromaDB 连接问题
确保 ChromaDB 服务已启动，端口 8001 可访问。

### Celery 任务不执行
检查 Redis 连接和 Celery worker 状态。

## 扩展服务

如需添加其他服务（如 Milvus、Weaviate、Elasticsearch），可参考现有服务配置在 `docker-compose.yml` 中添加。