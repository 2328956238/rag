# RAG 智能知识库系统

基于 Django + FastAPI + LangChain 的 RAG（检索增强生成）系统，支持文档上传、向量检索和智能问答。

## 功能特性

- **文档管理**：支持 PDF、DOCX、TXT 格式文档上传、解析和分块
- **向量检索**：使用 ChromaDB 存储和检索文档向量
- **智能问答**：基于 OpenAI GPT 模型的上下文问答
- **数据持久化**：使用 Django ORM 替代内存字典，支持 SQLite/PostgreSQL
- **环境配置**：使用 django-environ 管理敏感配置
- **容器化部署**：提供 Dockerfile 和 docker-compose.yml
- **认证授权**：集成 JWT 认证和权限控制
- **API 文档**：自动生成 Swagger/OpenAPI 文档
- **日志系统**：配置日志输出到文件和控制台
- **输入校验**：使用 DRF Serializers 增强数据验证
- **异步任务**：Celery + Redis 实现异步文档处理
- **Redis 缓存**：加速检索和会话管理

## 技术栈

### 后端
- **Django 6.0**：Web 框架
- **Django REST Framework**：REST API
- **FastAPI**：高性能 API（部分接口）
- **LangChain**：LLM 应用框架
- **ChromaDB**：向量数据库
- **OpenAI API**：LLM 服务

### 基础设施
- **PostgreSQL/SQLite**：关系数据库
- **Redis**：缓存和消息队列
- **Celery**：异步任务队列
- **Gunicorn**：WSGI 服务器
- **Uvicorn**：ASGI 服务器

### 开发工具
- **django-environ**：环境变量管理
- **drf-spectacular**：OpenAPI 文档生成
- **djangorestframework-simplejwt**：JWT 认证
- **django-redis**：Redis 缓存后端

## 项目结构

```
rag_app/
├── app/                    # FastAPI 应用（旧版）
│   ├── api/               # API 路由
│   ├── services/          # 业务服务
│   └── config.py          # 配置
├── rag/                   # Django 应用
│   ├── models.py          # 数据模型
│   ├── views.py           # DRF 视图
│   ├── serializers.py     # 序列化器
│   ├── tasks.py           # Celery 任务
│   ├── urls.py            # URL 路由
│   └── admin.py           # 管理后台
├── rag_project/           # Django 项目配置
│   ├── settings.py        # 项目设置
│   ├── urls.py            # 主 URL 配置
│   └── celery.py          # Celery 配置
├── storage/               # 文件存储
│   ├── documents/         # 上传的文档
│   └── chroma_db/         # 向量数据库
├── requirements.txt       # Python 依赖
├── Dockerfile            # Docker 镜像配置
├── docker-compose.yml    # Docker 编排配置
├── .env.example          # 环境变量示例
└── manage.py             # Django 管理脚本
```

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd rag_app

# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 复制环境变量文件
cp .env.example .env

# 编辑 .env 文件，设置你的配置
# 至少需要设置 OPENAI_API_KEY
```

### 3. 数据库迁移

```bash
# 应用数据库迁移
python manage.py migrate

# 创建超级用户
python manage.py createsuperuser
```

### 4. 启动服务

#### 方式一：使用 Docker Compose（推荐）

```bash
# 启动所有服务
docker-compose up -d

# 查看日志
docker-compose logs -f
```

#### 方式二：手动启动

```bash
# 启动 Redis
redis-server

# 启动 Celery worker（新终端）
celery -A rag_project worker --loglevel=info

# 启动 Celery beat（新终端，如果需要定时任务）
celery -A rag_project beat --loglevel=info

# 启动 Django 开发服务器
python manage.py runserver

# 启动 FastAPI 服务器（如果需要）
uvicorn app.main:app --reload --port 8001
```

### 5. 访问服务

- **Django Admin**：http://localhost:8000/admin
- **API 文档**：http://localhost:8000/api/swagger/
- **健康检查**：http://localhost:8000/api/health/

## API 使用示例

### 1. 获取 JWT Token

```bash
curl -X POST http://localhost:8000/api/token/ \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "admin123"}'
```

### 2. 上传文档

```bash
curl -X POST http://localhost:8000/api/upload/ \
  -H "Authorization: Bearer <your-token>" \
  -F "file=@/path/to/document.pdf"
```

### 3. 查询问答

```bash
curl -X POST http://localhost:8000/api/query/ \
  -H "Authorization: Bearer <your-token>" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "什么是人工智能？",
    "k": 3
  }'
```

## 配置说明

### 数据库配置

默认使用 SQLite，如需使用 PostgreSQL：

1. 安装 PostgreSQL 驱动：`pip install psycopg2-binary`
2. 修改 `.env` 文件：
   ```
   DATABASE_URL=postgres://user:password@localhost:5432/ragdb
   ```
3. 重新运行迁移

### 向量数据库

当前使用 ChromaDB，可替换为：

- **Milvus**：高性能向量数据库
- **FAISS**：Facebook 的向量相似性搜索库
- **Weaviate**：开源向量搜索引擎

替换方法：修改 `app/services/vector_service.py` 中的实现。

### 日志配置

日志默认输出到：
- 控制台：INFO 级别及以上
- 文件：`logs/django.log`（DEBUG 级别）
- Celery 日志：`logs/celery.log`

可在 `rag_project/settings.py` 中调整日志配置。

## 部署指南

### 生产环境部署

1. **安全配置**：
   - 设置 `DEBUG=False`
   - 生成强密钥：`python -c "import secrets; print(secrets.token_urlsafe(50))"`
   - 配置 HTTPS（使用 Nginx + Let's Encrypt）

2. **性能优化**：
   - 使用 PostgreSQL 替代 SQLite
   - 配置 Redis 持久化
   - 调整 Gunicorn worker 数量

3. **监控告警**：
   - 配置 Sentry 错误监控
   - 使用 Prometheus + Grafana 监控指标
   - 设置日志轮转

### Kubernetes 部署

提供 `k8s/` 目录下的 Kubernetes 配置文件（可选）：
- `deployment.yaml`：应用部署
- `service.yaml`：服务暴露
- `ingress.yaml`：入口配置
- `configmap.yaml`：配置管理
- `secret.yaml`：敏感信息

## 开发指南

### 添加新功能

1. **创建数据模型**：在 `rag/models.py` 中定义
2. **创建序列化器**：在 `rag/serializers.py` 中定义
3. **创建视图**：在 `rag/views.py` 中定义
4. **配置路由**：在 `rag/urls.py` 中添加
5. **注册到 Admin**：在 `rag/admin.py` 中注册

### 运行测试

```bash
# 运行 Django 测试
python manage.py test

# 运行特定应用测试
python manage.py test rag
```

### 代码规范

- 遵循 PEP 8 编码规范
- 使用 Black 格式化代码
- 使用 isort 排序导入
- 使用 flake8 进行代码检查

## 故障排除

### 常见问题

1. **Redis 连接失败**：
   - 检查 Redis 服务是否运行
   - 验证 `REDIS_URL` 配置

2. **OpenAI API 错误**：
   - 检查 `OPENAI_API_KEY` 是否正确
   - 验证网络连接

3. **数据库迁移失败**：
   - 删除 `db.sqlite3` 文件重新迁移
   - 检查模型定义是否正确

4. **文件上传失败**：
   - 检查 `storage/` 目录权限
   - 验证文件大小限制

### 获取帮助

- 查看日志文件：`logs/django.log`
- 启用调试模式：设置 `DEBUG=True`
- 使用 Django Shell：`python manage.py shell`

## 许可证

MIT License

## 贡献指南

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建功能分支：`git checkout -b feature/your-feature`
3. 提交更改：`git commit -am 'Add some feature'`
4. 推送到分支：`git push origin feature/your-feature`
5. 提交 Pull Request# rag
