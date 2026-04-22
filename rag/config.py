# Django settings for RAG app
from django.conf import settings


class Settings:
    """模块原 config.settings"""
    openai_api_key = settings.OPENAI_API_KEY
    openai_base_url = getattr(settings, 'OPENAI_BASE_URL', '')
    openai_model = settings.OPENAI_MODEL
    embedding_model = settings.EMBEDDING_MODEL
    embedding_api_key = getattr(settings, 'EMBEDDING_API_KEY', '')
    embedding_base_url = getattr(settings, 'EMBEDDING_BASE_URL', '')
    vector_store_type = getattr(settings, 'VECTOR_STORE_TYPE', 'chroma')
    chroma_persist_directory = settings.CHROMA_PERSIST_DIRECTORY
    faiss_index_path = getattr(settings, 'FAISS_INDEX_PATH', '')
    chunk_size = settings.CHUNK_SIZE
    chunk_overlap = settings.CHUNK_OVERLAP


settings = Settings()
