# FastAPI入口文件
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
import os

# 初始化Django以便使用ORM
try:
    from app.django_init import django
    print("✓ Django已初始化，ORM可用")
except Exception as e:
    print(f"⚠ Django初始化失败: {e}")

# 创建必要的存储目录
os.makedirs(settings.chroma_persist_directory, exist_ok=True)
os.makedirs(settings.documents_storage, exist_ok=True)

app = FastAPI(
    title="RAG智能知识库问答系统",
    description="基于LangChain+向量数据库的RAG系统",
    version="1.0.0"
)

# CORS跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "RAG智能知识库问答系统", "status": "running"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


# 路由注册（后续添加）
from app.api import documents, chat
app.include_router(documents.router, prefix="/api/documents", tags=["文档管理"])
app.include_router(chat.router, prefix="/api/chat", tags=["问答"])