# 向量服务：支持多种向量数据库（Chroma, FAISS, Milvus, Weaviate）
import os
import logging
from typing import List, Tuple
from django.conf import settings

logger = logging.getLogger(__name__)


class VectorService:
    """向量服务 - 管理向量存储和相似度检索"""

    def __init__(self):
        self._embeddings = None
        self._vectorstore = None
        self._vector_store_type = None
        self.max_retries = 3
        self.retry_delay = 1.0  # 秒

    def _retry_with_backoff(self, func, *args, **kwargs):
        """带指数退避的重试机制"""
        import time
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                # 检查是否为速率限制错误（429）或可重试错误
                if hasattr(e, 'status_code') and e.status_code == 429:
                    logger.warning(f"速率限制（429），第 {attempt + 1} 次重试，等待 {self.retry_delay * (2 ** attempt)} 秒")
                else:
                    logger.warning(f"操作失败，第 {attempt + 1} 次重试: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))  # 指数退避
                else:
                    break
        raise last_exception

    @property
    def embeddings(self):
        """获取 embedding 模型（延迟加载）"""
        if self._embeddings is None:
            from langchain_openai import OpenAIEmbeddings

            # 优先使用专用 embedding 配置，否则回退到通用 OpenAI 配置
            api_key = getattr(settings, 'EMBEDDING_API_KEY', '') or getattr(settings, 'OPENAI_API_KEY', '')
            base_url = getattr(settings, 'EMBEDDING_BASE_URL', '') or getattr(settings, 'OPENAI_BASE_URL', '')
            model = getattr(settings, 'EMBEDDING_MODEL', 'text-embedding-3-small')

            embedding_kwargs = {
                "model": model,
                "openai_api_key": api_key,
            }
            if base_url:
                embedding_kwargs["base_url"] = base_url

            logger.info(f"Embedding 初始化: model={model}, base_url={base_url or '(default)'}")
            try:
                self._embeddings = OpenAIEmbeddings(**embedding_kwargs)
            except Exception as e:
                logger.error(f"Embedding 初始化失败: {e}")
                raise
        return self._embeddings

    @property
    def vector_store_type(self):
        """获取向量存储类型（延迟加载）"""
        if self._vector_store_type is None:
            self._vector_store_type = getattr(settings, 'VECTOR_STORE_TYPE', 'chroma').lower()
        return self._vector_store_type

    @property
    def vectorstore(self):
        """获取向量数据库（延迟加载）"""
        if self._vectorstore is None:
            self._vectorstore = self._init_vectorstore()
        return self._vectorstore

    def _init_vectorstore(self):
        """根据配置初始化向量存储"""
        if self.vector_store_type == "chroma":
            return self._init_chroma()
        elif self.vector_store_type == "faiss":
            return self._init_faiss()
        elif self.vector_store_type == "milvus":
            return self._init_milvus()
        elif self.vector_store_type == "weaviate":
            return self._init_weaviate()
        else:
            raise ValueError(f"不支持的向量存储类型: {self.vector_store_type}")

    def _init_chroma(self):
        """初始化 Chroma 向量数据库"""
        from langchain_community.vectorstores import Chroma

        os.makedirs(settings.CHROMA_PERSIST_DIRECTORY, exist_ok=True)

        return Chroma(
            persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
            embedding_function=self.embeddings,
            collection_name="knowledge_base"
        )

    def _init_faiss(self):
        """初始化 FAISS 向量数据库"""
        from langchain_community.vectorstores import FAISS

        faiss_path = getattr(settings, 'FAISS_INDEX_PATH', '')
        if faiss_path and os.path.exists(faiss_path):
            logger.info(f"从 {faiss_path} 加载 FAISS 索引")
            try:
                return FAISS.load_local(
                    folder_path=faiss_path,
                    embeddings=self.embeddings,
                    allow_dangerous_deserialization=True
                )
            except Exception as e:
                logger.warning(f"加载 FAISS 索引失败: {e}，将创建新索引")

        # 创建新的空索引
        logger.info("创建新的 FAISS 索引")
        from langchain_community.docstore.in_memory import InMemoryDocstore
        import faiss

        # 动态获取嵌入维度
        try:
            test_embedding = self.embeddings.embed_query("test")
            dimension = len(test_embedding)
            logger.info(f"检测到嵌入维度: {dimension}")
        except Exception as e:
            logger.warning(f"无法获取嵌入维度，使用默认值 1536: {e}")
            dimension = 1536

        index = faiss.IndexFlatL2(dimension)
        return FAISS(
            embedding_function=self.embeddings,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={}
        )

    def _init_milvus(self):
        """初始化 Milvus 向量数据库"""
        from langchain_community.vectorstores import Milvus

        return Milvus(
            embedding_function=self.embeddings,
            collection_name=getattr(settings, 'MILVUS_COLLECTION', 'rag_knowledge'),
            connection_args={
                "host": getattr(settings, 'MILVUS_HOST', 'localhost'),
                "port": getattr(settings, 'MILVUS_PORT', 19530)
            },
            auto_id=True
        )

    def _init_weaviate(self):
        """初始化 Weaviate 向量数据库"""
        from langchain_community.vectorstores import Weaviate
        import weaviate

        client = weaviate.Client(
            url=f"{getattr(settings, 'WEAVIATE_SCHEME', 'http')}://"
                f"{getattr(settings, 'WEAVIATE_HOST', 'localhost')}:"
                f"{getattr(settings, 'WEAVIATE_PORT', 8080)}"
        )

        return Weaviate(
            client=client,
            index_name="Document",
            text_key="text",
            embedding=self.embeddings,
            by_text=False
        )

    def add_documents(self, documents: List, doc_id: str) -> None:
        """添加文档块到向量数据库"""
        for doc in documents:
            doc.metadata["doc_id"] = doc_id

        self.vectorstore.add_documents(documents)

        # FAISS 需要手动保存
        if self.vector_store_type == "faiss":
            faiss_path = getattr(settings, 'FAISS_INDEX_PATH', '')
            if faiss_path:
                os.makedirs(os.path.dirname(faiss_path), exist_ok=True)
                self.vectorstore.save_local(faiss_path)

        logger.info(f"已添加 {len(documents)} 个文本块到向量数据库({self.vector_store_type})")

    def similarity_search(self, query: str, k: int = 3) -> List:
        """相似度检索（带重试机制）"""
        def search():
            return self.vectorstore.similarity_search(query=query, k=k)
        try:
            return self._retry_with_backoff(search)
        except Exception as e:
            logger.error(f"相似度检索失败: {e}")
            raise

    def similarity_search_with_score(self, query: str, k: int = 3) -> List[Tuple]:
        """相似度检索（带分数和重试机制）"""
        def search_with_score():
            return self.vectorstore.similarity_search_with_score(query=query, k=k)
        try:
            return self._retry_with_backoff(search_with_score)
        except Exception as e:
            logger.error(f"相似度检索（带分数）失败: {e}")
            raise

    def delete_by_doc_id(self, doc_id: str):
        """按文档ID删除向量"""
        if self.vector_store_type == "chroma":
            try:
                self.vectorstore.delete(where={"doc_id": doc_id})
            except Exception as e:
                logger.warning(f"Chroma 删除失败: {e}")
        elif self.vector_store_type == "faiss":
            logger.warning("FAISS 不支持按文档ID删除，需要重建索引")
        else:
            logger.warning(f"向量存储类型 {self.vector_store_type} 暂不支持按文档ID删除")

        logger.info(f"已删除文档 {doc_id} 的向量({self.vector_store_type})")

    def health_check(self) -> dict:
        """健康检查：验证向量存储和嵌入模型是否正常"""
        status = {
            "vector_store_type": self.vector_store_type,
            "embeddings_loaded": self._embeddings is not None,
            "vectorstore_loaded": self._vectorstore is not None,
            "status": "unknown",
            "details": {}
        }
        try:
            # 测试嵌入模型
            if self._embeddings:
                test_embedding = self.embeddings.embed_query("health check")
                status["details"]["embedding_dim"] = len(test_embedding)
                status["details"]["embedding_test"] = "success"
            else:
                status["details"]["embedding_test"] = "not_loaded"

            # 测试向量存储
            if self._vectorstore:
                # 尝试一个简单的相似度搜索（空查询或小查询）
                results = self.vectorstore.similarity_search(query="test", k=1)
                status["details"]["vectorstore_test"] = f"success, returned {len(results)} results"
            else:
                status["details"]["vectorstore_test"] = "not_loaded"

            status["status"] = "healthy"
        except Exception as e:
            status["status"] = "unhealthy"
            status["details"]["error"] = str(e)
            logger.error(f"健康检查失败: {e}")

        return status


# 全局单例
vector_service = VectorService()
