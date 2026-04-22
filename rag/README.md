# RAG 知识库系统

基于 Django + LangChain + ChromaDB + OpenAI 的 RAG（检索增强生成）系统。

---

## 项目架构

```
┌─────────────────────────────────────────────────────────────────┐
│                          HTTP 请求                               │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    views.py (Django REST API)                    │
│  - upload_document    上传文档                                    │
│  - list_documents     列出文档                                    │
│  - delete_document    删除文档                                    │
│  - chat               问答                                        │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      services/ (业务逻辑)                         │
├─────────────────────────────────────────────────────────────────┤
│  document_ervice.py                                              │
│  └─ 功能：加载 PDF/DOCX/TXT 文件，切分成小块                       │
│     依赖：langchain_community.document_loaders                   │
│                                                              │
│  vector_service.py                                              │
│  └─ 功能：将文本块转为向量，存入 Chroma 数据库                    │
│     依赖：langchain_community, chromadb, openai                  │
│                                                              │
│  llm_service.py                                                 │
│  └─ 功能：基于检索结果调用 GPT 生成答案                           │
│     依赖：langchain_openai                                       │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                        外部服务                                   │
├──────────────────┬──────────────────┬───────────────────────────┤
│  文件系统         │  Chroma DB       │  OpenAI API               │
│  storage/docs/   │  storage/chroma/ │  GPT + Embedding          │
└──────────────────┴──────────────────┴───────────────────────────┘
```

---

## 数据流

### 上传文档流程
```
用户上传 PDF → 文件保存到 storage/documents/
                ↓
           document_service 解析
                ↓
           分成 500 字符的小块
                ↓
           vector_service 转为向量
                ↓
           存入 Chroma 数据库
```

### 问答流程
```
用户提问 "什么是 RAG？"
                ↓
           vector_service 检索
                ↓
           找到最相似的 3 个文本块
                ↓
           llm_service 调用 GPT
                ↓
           GPT 根据文档生成答案
                ↓
           返回答案 + 来源
```

---

## API 接口

| 方法 | 路径 | 说明 | 参数 |
|------|------|------|------|
| POST | `/api/documents/upload` | 上传文档 | `file` (FormData) |
| GET | `/api/documents/list` | 列出文档 | - |
| DELETE | `/api/documents/<doc_id>` | 删除文档 | - |
| POST | `/api/chat` | 问答 | `question`, `session_id`(可选), `k`(可选) |
| GET | `/api/chat/history/<session_id>` | 获取历史 | - |
| GET | `/api/chat/sessions` | 列出会话 | - |

---

## 配置项

在 `rag_project/settings.py` 中配置：

```python
OPENAI_API_KEY = 'sk-xxx'          # OpenAI API 密钥
OPENAI_MODEL = 'gpt-4o-mini'       # GPT 模型
EMBEDDING_MODEL = 'text-embedding-3-small'  # 向量模型
CHROMA_PERSIST_DIRECTORY = 'storage/chroma_db'  # 向量库路径
DOCUMENTS_STORAGE = 'storage/documents'  # 文档存储路径
CHUNK_SIZE = 500                   # 文本块大小
CHUNK_OVERLAP = 50                 # 块重叠大小
```

---

## 依赖

```
django
djangorestframework
django-cors-headers
langchain
langchain-community
langchain-openai
chromadb
openai
python-docx  # 支持 docx
pypdf        # 支持 pdf
```

---

## 运行

```bash
# 安装依赖
pip install -r requirements.txt

# 迁移数据库
python manage.py migrate

# 启动服务
python manage.py runserver 8000
```

---

## 后续完善

- [ ] 使用 Django ORM 数据库存储文档和会话
- [ ] 添加用户认证
- [ ] 添加前端页面
- [ ] 支持更多文件类型
- [ ] 添加异步处理（Celery）