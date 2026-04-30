# 向量服务：支持多种向量数据库（Chroma, FAISS, Milvus, Weaviate）
# 新增：IndexIVFPQ、增量更新、批量处理、对比实验
import os
import time
import logging
import numpy as np
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from django.conf import settings

logger = logging.getLogger(__name__)


@dataclass
class BatchResult:
    """批量处理结果"""
    success_count: int = 0
    failed_count: int = 0
    total_time_ms: float = 0.0
    errors: List[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    """检索结果"""
    doc_id: str
    score: float
    content: str
    metadata: dict
    rank: int


class VectorService:
    """向量服务 - 管理向量存储和相似度检索"""

    def __init__(self):
        self._embeddings = None
        self._vectorstore = None
        self._vector_store_type = None
        self._faiss_manager = None
        self.max_retries = 3
        self.retry_delay = 1.0  # 秒

    def _retry_with_backoff(self, func, *args, **kwargs):
        """带指数退避的重试机制"""
        import time as _time
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if hasattr(e, 'status_code') and e.status_code == 429:
                    logger.warning(
                        f"速率限制（429），第 {attempt + 1} 次重试，"
                        f"等待 {self.retry_delay * (2 ** attempt)} 秒"
                    )
                else:
                    logger.warning(
                        f"操作失败，第 {attempt + 1} 次重试: {e}"
                    )
                if attempt < self.max_retries - 1:
                    _time.sleep(self.retry_delay * (2 ** attempt))
                else:
                    break
        raise last_exception

    @property
    def embeddings(self):
        """获取 embedding 模型（延迟加载）"""
        if self._embeddings is None:
            from langchain_openai import OpenAIEmbeddings

            api_key = (
                getattr(settings, 'EMBEDDING_API_KEY', '')
                or getattr(settings, 'OPENAI_API_KEY', '')
            )
            base_url = (
                getattr(settings, 'EMBEDDING_BASE_URL', '')
                or getattr(settings, 'OPENAI_BASE_URL', '')
            )
            model = getattr(settings, 'EMBEDDING_MODEL', 'text-embedding-3-small')

            embedding_kwargs = {
                "model": model,
                "openai_api_key": api_key,
            }
            if base_url:
                embedding_kwargs["base_url"] = base_url

            logger.info(
                f"Embedding 初始化: model={model}, "
                f"base_url={base_url or '(default)'}"
            )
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
            self._vector_store_type = (
                getattr(settings, 'VECTOR_STORE_TYPE', 'chroma').lower()
            )
        return self._vector_store_type

    @property
    def vectorstore(self):
        """获取向量数据库（延迟加载）"""
        if self._vectorstore is None:
            self._vectorstore = self._init_vectorstore()
        return self._vectorstore

    @property
    def faiss_manager(self):
        """获取 FAISS 索引管理器（延迟加载）"""
        if self._faiss_manager is None and self.vector_store_type == "faiss":
            from rag.services.faiss_index_manager import FaissIndexManager, FaissIndexConfig

            # 从 settings 读取 IndexIVFPQ 配置
            index_type = getattr(
                settings, 'FAISS_INDEX_TYPE', 'ivfpq'
            )
            nlist = getattr(settings, 'FAISS_NLIST', 100)
            nprobe = getattr(settings, 'FAISS_NPROBE', 10)
            m = getattr(settings, 'FAISS_M', 64)

            config = FaissIndexConfig(
                index_type=index_type,
                nlist=nlist,
                nprobe=nprobe,
                m=m,
            )
            self._faiss_manager = FaissIndexManager(config=config)

        return self._faiss_manager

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
            raise ValueError(
                f"不支持的向量存储类型: {self.vector_store_type}"
            )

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
        """
        初始化 FAISS 向量数据库
        
        现在使用 FaissIndexManager 替代 LangChain 的 FAISS 封装，
        以支持 IndexIVFPQ、增量更新等高级特性。
        """
        from langchain_community.vectorstores import FAISS

        faiss_path = getattr(settings, 'FAISS_INDEX_PATH', '')
        if faiss_path and os.path.exists(faiss_path):
            index_file = os.path.join(faiss_path, 'index.faiss')
            if os.path.exists(index_file):
                logger.info(f"从 {faiss_path} 加载 FAISS 索引")
                try:
                    return FAISS.load_local(
                        folder_path=faiss_path,
                        embeddings=self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                except Exception as e:
                    logger.warning(
                        f"加载 FAISS 索引失败: {e}，将创建新索引"
                    )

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
            logger.warning(
                f"无法获取嵌入维度，使用默认值 1536: {e}"
            )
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
            collection_name=getattr(
                settings, 'MILVUS_COLLECTION', 'rag_knowledge'
            ),
            connection_args={
                "host": getattr(settings, 'MILVUS_HOST', 'localhost'),
                "port": getattr(settings, 'MILVUS_PORT', 19530),
            },
            auto_id=True,
        )

    def _init_weaviate(self):
        """初始化 Weaviate 向量数据库"""
        from langchain_community.vectorstores import Weaviate
        import weaviate

        client = weaviate.Client(
            url=(
                f"{getattr(settings, 'WEAVIATE_SCHEME', 'http')}://"
                f"{getattr(settings, 'WEAVIATE_HOST', 'localhost')}:"
                f"{getattr(settings, 'WEAVIATE_PORT', 8080)}"
            )
        )

        return Weaviate(
            client=client,
            index_name="Document",
            text_key="text",
            embedding=self.embeddings,
            by_text=False,
        )

    # ── 单文档添加 ──────────────────────────────────────────────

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

        logger.info(
            f"已添加 {len(documents)} 个文本块到向量数据库"
            f"({self.vector_store_type})"
        )

    # ── 批量处理（新增） ─────────────────────────────────────────

    def add_documents_batch(
        self,
        documents_list: List[Tuple[str, List]],
        batch_size: int = 100,
    ) -> BatchResult:
        """
        批量添加文档（支持 FAISS 增量更新）
        
        Args:
            documents_list: [(doc_id, [Document, ...]), ...]
            batch_size: 每批处理的文档数
        
        Returns:
            BatchResult 处理结果
        """
        result = BatchResult()
        start_time = time.time()

        total = len(documents_list)
        logger.info(f"开始批量处理 {total} 个文档")

        for i in range(0, total, batch_size):
            batch = documents_list[i:i + batch_size]
            batch_start = time.time()

            for doc_id, documents in batch:
                try:
                    # 如果有 FAISS 管理器，使用增量添加
                    if (
                        self.vector_store_type == "faiss"
                        and self._faiss_manager is not None
                    ):
                        self._add_to_faiss_manager(doc_id, documents)
                    else:
                        self.add_documents(documents, doc_id)
                    result.success_count += 1
                except Exception as e:
                    result.failed_count += 1
                    error_msg = f"文档 {doc_id} 处理失败: {e}"
                    result.errors.append(error_msg)
                    logger.error(error_msg)

            batch_elapsed = (time.time() - batch_start) * 1000
            logger.info(
                f"批次 {i // batch_size + 1}/{(total + batch_size - 1) // batch_size}: "
                f"耗时 {batch_elapsed:.0f}ms, "
                f"成功 {result.success_count}, 失败 {result.failed_count}"
            )

            # 批次间短暂休眠（防止 API 限流）
            if i + batch_size < total:
                time.sleep(0.1)

        result.total_time_ms = (time.time() - start_time) * 1000
        logger.info(
            f"批量处理完成: "
            f"总耗时 {result.total_time_ms:.0f}ms, "
            f"成功 {result.success_count}, 失败 {result.failed_count}"
        )
        return result

    def _add_to_faiss_manager(self, doc_id: str, documents: List):
        """使用 FaissIndexManager 添加文档"""
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        # 批量计算 embedding
        embeddings = self.embeddings.embed_documents(texts)
        embedding_vectors = [np.array(e) for e in embeddings]

        # 使用增量添加
        doc_ids = [f"{doc_id}_{i}" for i in range(len(texts))]
        self.faiss_manager.incremental_add(
            doc_ids=doc_ids,
            embeddings=embedding_vectors,
            texts=texts,
            metadatas=metadatas,
        )

    # ── 检索 ────────────────────────────────────────────────────

    def similarity_search(self, query: str, k: int = 3) -> List:
        """相似度检索（带重试机制）"""
        def search():
            return self.vectorstore.similarity_search(query=query, k=k)

        try:
            return self._retry_with_backoff(search)
        except Exception as e:
            logger.error(f"相似度检索失败: {e}")
            raise

    def similarity_search_with_score(
        self, query: str, k: int = 3
    ) -> List[Tuple]:
        """相似度检索（带分数和重试机制）"""
        def search_with_score():
            return self.vectorstore.similarity_search_with_score(
                query=query, k=k
            )

        try:
            return self._retry_with_backoff(search_with_score)
        except Exception as e:
            logger.error(f"相似度检索（带分数）失败: {e}")
            raise

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        mmr_kwargs: Optional[dict] = None,
    ) -> List[RetrievalResult]:
        """
        混合检索：MMR + 分数排序
        
        Args:
            query: 查询
            k: 返回结果数
            mmr_kwargs: MMR 参数，如 {"lambda_mult": 0.5}
        
        Returns:
            [RetrievalResult, ...]
        """
        try:
            # 1. 带分数的精确检索
            scored_docs = self.similarity_search_with_score(query, k=k * 2)

            # 2. MMR 多样化重排序
            if mmr_kwargs and self.vector_store_type == "chroma":
                mmr_docs = self.vectorstore.max_marginal_relevance_search(
                    query=query,
                    k=k,
                    **mmr_kwargs,
                )
                # 合并 MMR 结果和分数结果
                results = []
                mmr_contents = {d.page_content[:100] for d in mmr_docs}
                for doc, score in scored_docs:
                    if doc.page_content[:100] in mmr_contents:
                        results.append(RetrievalResult(
                            doc_id=doc.metadata.get("doc_id", ""),
                            score=float(score),
                            content=doc.page_content,
                            metadata=doc.metadata,
                            rank=len(results) + 1,
                        ))
                if len(results) < k:
                    for doc, score in scored_docs:
                        if doc.page_content[:100] not in mmr_contents:
                            results.append(RetrievalResult(
                                doc_id=doc.metadata.get("doc_id", ""),
                                score=float(score),
                                content=doc.page_content,
                                metadata=doc.metadata,
                                rank=len(results) + 1,
                            ))
                return results[:k]

            # 默认：按分数排序返回
            results = []
            for i, (doc, score) in enumerate(scored_docs[:k]):
                results.append(RetrievalResult(
                    doc_id=doc.metadata.get("doc_id", ""),
                    score=float(score),
                    content=doc.page_content,
                    metadata=doc.metadata,
                    rank=i + 1,
                ))
            return results

        except Exception as e:
            logger.error(f"混合检索失败: {e}")
            raise

    # ── 删除 ────────────────────────────────────────────────────

    def delete_by_doc_id(self, doc_id: str):
        """按文档ID删除向量"""
        if self.vector_store_type == "chroma":
            try:
                self.vectorstore.delete(where={"doc_id": doc_id})
            except Exception as e:
                logger.warning(f"Chroma 删除失败: {e}")
        elif self.vector_store_type == "faiss":
            if self._faiss_manager is not None:
                self._faiss_manager.delete_by_doc_id(doc_id)
            else:
                logger.warning("FAISS 不支持按文档ID删除，需要重建索引")
        else:
            logger.warning(
                f"向量存储类型 {self.vector_store_type} "
                f"暂不支持按文档ID删除"
            )

        logger.info(
            f"已删除文档 {doc_id} 的向量({self.vector_store_type})"
        )

    # ── 索引维护 ────────────────────────────────────────────────

    def rebuild_faiss_index(self) -> dict:
        """
        重建 FAISS 索引（优化索引结构）
        
        Returns:
            {"status": str, "total_vectors": int}
        """
        if self.vector_store_type != "faiss":
            return {
                "status": "skipped",
                "message": f"当前存储类型为 {self.vector_store_type}，非 FAISS",
            }

        if self._faiss_manager is None:
            return {
                "status": "skipped",
                "message": "FAISS 管理器未初始化",
            }

        self._faiss_manager.rebuild_index()
        return {
            "status": "success",
            "total_vectors": self._faiss_manager._total_vectors,
        }

    def get_faiss_stats(self) -> dict:
        """获取 FAISS 索引统计"""
        if self.vector_store_type != "faiss" or self._faiss_manager is None:
            return {"status": "not_available"}
        return self._faiss_manager.get_stats()

    # ── 健康检查 ────────────────────────────────────────────────

    def health_check(self) -> dict:
        """健康检查：验证向量存储和嵌入模型是否正常"""
        status = {
            "vector_store_type": self.vector_store_type,
            "embeddings_loaded": self._embeddings is not None,
            "vectorstore_loaded": self._vectorstore is not None,
            "status": "unknown",
            "details": {},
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
                results = self.vectorstore.similarity_search(query="test", k=1)
                status["details"]["vectorstore_test"] = (
                    f"success, returned {len(results)} results"
                )
            else:
                status["details"]["vectorstore_test"] = "not_loaded"

            # FAISS 统计
            if self.vector_store_type == "faiss" and self._faiss_manager is not None:
                status["details"]["faiss_stats"] = self._faiss_manager.get_stats()

            status["status"] = "healthy"
        except Exception as e:
            status["status"] = "unhealthy"
            status["details"]["error"] = str(e)
            logger.error(f"健康检查失败: {e}")

        return status


# 全局单例
vector_service = VectorService()
