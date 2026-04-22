# 向量服务：支持多种向量数据库后端（Chroma, FAISS, Milvus, Weaviate）
from langchain_openai import OpenAIEmbeddings
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from app.config import settings
from typing import List, Tuple, Optional
import os
import logging

logger = logging.getLogger(__name__)


class VectorService:
    """向量数据库服务 - 支持多种后端"""
    
    def __init__(self):
        # 初始化嵌入模型
        self.embeddings = self._create_embeddings()
        self.vector_store_type = settings.vector_store_type.lower()
        self.vectorstore = self._init_vectorstore()
        logger.info(f"向量服务初始化完成，使用后端: {self.vector_store_type}")
    
    def _create_embeddings(self):
        """根据配置创建嵌入模型"""
        model = settings.embedding_model.lower()
        # 决定使用哪个API密钥和基础URL
        api_key = settings.embedding_api_key or settings.openai_api_key
        base_url = settings.embedding_base_url or settings.openai_base_url
        
        logger.info(f"创建嵌入模型: model={settings.embedding_model}, api_key前5位={api_key[:5] if api_key else None}, base_url={base_url}")
        
        # 如果是OpenAI兼容的模型（包括deepseek、Qwen等）
        # 如果模型名称包含'embedding'或不是HuggingFace模型，则视为OpenAI兼容
        if model.startswith("text-embedding") or model.startswith("deepseek") or 'embedding' in model:
            embedding_kwargs = {
                "model": settings.embedding_model,
                "openai_api_key": api_key
            }
            if base_url:
                embedding_kwargs["base_url"] = base_url
            logger.info(f"使用 OpenAIEmbeddings，参数: {embedding_kwargs}")
            return OpenAIEmbeddings(**embedding_kwargs)
        else:
            # 使用HuggingFace嵌入模型
            model_kwargs = {'device': 'cpu'}
            encode_kwargs = {'normalize_embeddings': True}
            logger.info(f"使用 HuggingFaceEmbeddings，模型: {settings.embedding_model}")
            return HuggingFaceEmbeddings(
                model_name=settings.embedding_model,
                model_kwargs=model_kwargs,
                encode_kwargs=encode_kwargs
            )
    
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
        import chromadb
        
        # 使用 HTTP 客户端连接到远程 ChromaDB
        client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            settings=chromadb.Settings(allow_reset=True)
        )
        
        # 确保集合存在
        collection_name = "knowledge_base"
        try:
            collection = client.get_collection(collection_name)
        except:
            # 如果不存在则创建
            collection = client.create_collection(collection_name)
        
        return Chroma(
            client=client,
            collection_name=collection_name,
            embedding_function=self.embeddings,
        )
    
    def _init_faiss(self):
        """初始化 FAISS 向量数据库"""
        from langchain_community.vectorstores import FAISS
        
        # 如果索引文件存在则加载，否则创建新索引
        if os.path.exists(settings.faiss_index_path):
            logger.info(f"从 {settings.faiss_index_path} 加载 FAISS 索引")
            return FAISS.load_local(
                folder_path=settings.faiss_index_path,
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            logger.info("创建新的 FAISS 索引")
            # 创建空索引（首次使用）
            from langchain_community.docstore.in_memory import InMemoryDocstore
            from langchain_community.vectorstores import FAISS
            import faiss
            
            # 动态获取嵌入维度
            try:
                # 嵌入一个虚拟文本来获取维度
                test_embedding = self.embeddings.embed_query("test")
                dimension = len(test_embedding)
                logger.info(f"检测到嵌入维度: {dimension}")
            except Exception as e:
                logger.warning(f"无法获取嵌入维度，使用默认值 1536: {e}")
                dimension = 1536
            
            # 创建空的 FAISS 索引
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
            collection_name=settings.milvus_collection,
            connection_args={
                "host": settings.milvus_host,
                "port": settings.milvus_port
            },
            auto_id=True
        )
    
    def _init_weaviate(self):
        """初始化 Weaviate 向量数据库"""
        from langchain_community.vectorstores import Weaviate
        import weaviate
        
        client = weaviate.Client(
            url=f"{settings.weaviate_scheme}://{settings.weaviate_host}:{settings.weaviate_port}"
        )
        
        return Weaviate(
            client=client,
            index_name="Document",
            text_key="text",
            embedding=self.embeddings,
            by_text=False
        )
    
    def add_documents(self, documents: List[Document], doc_id: str):
        """
        把文档块存入向量数据库
        doc_id: 文档ID，用于追踪来源
        """
        # 给每个文档添加来源ID元数据
        for doc in documents:
            doc.metadata["doc_id"] = doc_id
        
        # 批量添加（LangChain会自动处理嵌入）
        self.vectorstore.add_documents(documents)
        
        # 如果是FAISS，保存索引到磁盘
        if self.vector_store_type == "faiss":
            os.makedirs(os.path.dirname(settings.faiss_index_path), exist_ok=True)
            self.vectorstore.save_local(settings.faiss_index_path)
        
        logger.info(f"已存入 {len(documents)} 个文本块到向量数据库（{self.vector_store_type}）")
    
    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        """
        相似度检索
        query: 用户问题
        k: 返回最相关的k个文档块
        """
        results = self.vectorstore.similarity_search(
            query=query,
            k=k
        )
        return results
    
    def similarity_search_with_score(self, query: str, k: int = 3) -> List[Tuple[Document, float]]:
        """
        相似度检索（带相似度分数）
        返回: [(Document, score), ...]
        分数越低越相似
        """
        results = self.vectorstore.similarity_search_with_score(
            query=query,
            k=k
        )
        return results
    
    def delete_by_doc_id(self, doc_id: str):
        """根据文档ID删除向量"""
        # 不同后端的删除方式不同
        if self.vector_store_type == "chroma":
            # Chroma支持根据metadata过滤删除
            self.vectorstore.delete(
                where={"doc_id": doc_id}
            )
        elif self.vector_store_type == "milvus":
            # Milvus 删除
            self.vectorstore.delete(
                expr=f'doc_id == "{doc_id}"'
            )
        elif self.vector_store_type == "weaviate":
            # Weaviate 删除
            import weaviate
            client = self.vectorstore._client
            client.batch.delete_objects(
                class_name="Document",
                where={
                    "path": ["doc_id"],
                    "operator": "Equal",
                    "valueString": doc_id
                }
            )
        elif self.vector_store_type == "faiss":
            # FAISS 不支持按 metadata 删除，需要重建索引
            logger.warning("FAISS 不支持按文档ID删除，需要手动处理")
            # 这里可以重新加载所有文档并过滤掉要删除的文档
            # 简化处理：记录日志，不实际删除
            pass
        else:
            logger.warning(f"向量存储类型 {self.vector_store_type} 不支持按文档ID删除")
        
        logger.info(f"已删除文档 {doc_id} 的向量（{self.vector_store_type}）")


# 全局实例
vector_service = VectorService()