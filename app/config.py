 # 项目配置
from pydantic_settings import BaseSettings
from typing import Optional, Literal
import os


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str = ""  # 从环境变量 OPENAI_API_KEY 读取
    openai_base_url: Optional[str] = ""  # 从环境变量 OPENAI_BASE_URL 读取
    openai_model: str = "gpt-4o-mini"  # 从环境变量 OPENAI_MODEL 读取
    embedding_model: str = "text-embedding-3-small"  # 从环境变量 EMBEDDING_MODEL 读取
    # 嵌入API专用配置（如果与OpenAI配置不同）
    embedding_api_key: Optional[str] = ""  # 从环境变量 EMBEDDING_API_KEY 读取
    embedding_base_url: Optional[str] = ""  # 从环境变量 EMBEDDING_BASE_URL 读取
    
    # 向量存储类型: chroma, faiss, milvus, weaviate
    vector_store_type: str = "chroma"  # 从环境变量 VECTOR_STORE_TYPE 读取
    
    # Chroma向量数据库存储路径
    chroma_persist_directory: str = "./storage/chroma_db"  # 从环境变量 CHROMA_PERSIST_DIRECTORY 读取
    chroma_host: str = "localhost"  # 从环境变量 CHROMA_HOST 读取
    chroma_port: int = 8000  # 从环境变量 CHROMA_PORT 读取
    
    # FAISS 配置
    faiss_index_path: str = "./storage/faiss_index"  # 从环境变量 FAISS_INDEX_PATH 读取
    
    # Milvus 配置
    milvus_host: str = "localhost"  # 从环境变量 MILVUS_HOST 读取
    milvus_port: int = 19530  # 从环境变量 MILVUS_PORT 读取
    milvus_collection: str = "rag_knowledge"  # 从环境变量 MILVUS_COLLECTION 读取
    
    # Weaviate 配置
    weaviate_host: str = "localhost"  # 从环境变量 WEAVIATE_HOST 读取
    weaviate_port: int = 8080  # 从环境变量 WEAVIATE_PORT 读取
    weaviate_scheme: str = "http"  # 从环境变量 WEAVIATE_SCHEME 读取
    
    # 文档存储路径
    documents_storage: str = "./storage/documents"  # 从环境变量 DOCUMENTS_STORAGE 读取
    
    # JWT配置
    secret_key: str = "your-secret-key-change-in-production"  # 从环境变量 SECRET_KEY 读取
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24  # 24小时
    
    # Redis配置
    redis_host: str = "localhost"  # 从环境变量 REDIS_HOST 读取
    redis_port: int = 6379  # 从环境变量 REDIS_PORT 读取
    redis_db: int = 0  # 从环境变量 REDIS_DB 读取
    
    # 分块配置
    chunk_size: int = 500  # 从环境变量 CHUNK_SIZE 读取
    chunk_overlap: int = 50  # 从环境变量 CHUNK_OVERLAP 读取
    
    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()