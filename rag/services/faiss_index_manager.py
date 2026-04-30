# FAISS 索引管理器
# 功能：支持 IndexFlatL2 / IndexIVFPQ 切换、增量更新、批量重建
import os
import time
import logging
import pickle
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass, field
from django.conf import settings

logger = logging.getLogger(__name__)


@dataclass
class FaissIndexConfig:
    """FAISS 索引配置"""
    index_type: str = "ivfpq"           # flat | ivfpq
    metric: str = "l2"                   # l2 | ip (内积)
    nlist: int = 100                     # IVF 聚类中心数
    nprobe: int = 10                     # 搜索时探访的聚类数
    m: int = 64                          # PQ 子量化器数
    nbits: int = 8                       # PQ 每个子量化器的比特数
    dim: int = 1536                      # 向量维度
    batch_size: int = 1000               # 批量添加时每批大小
    rebuild_threshold: int = 10000       # 触发增量重建的文档数
    use_gpu: bool = False                # 是否启用 GPU


class FaissIndexManager:
    """
    FAISS 索引管理器
    
    特性：
    - 支持 IndexFlatL2（精确搜索）和 IndexIVFPQ（近似搜索）
    - 增量添加（先缓存，积攒到阈值后重建）
    - 批量添加优化
    - 自动重建索引
    """

    def __init__(self, config: Optional[FaissIndexConfig] = None):
        self.config = config or FaissIndexConfig()
        self._index = None
        self._dim = self.config.dim
        self._pending_ids: List[str] = []       # 待添加的文档ID
        self._pending_embeddings: List[np.ndarray] = []
        self._pending_texts: List[str] = []
        self._pending_metadatas: List[dict] = []
        self._docstore: dict = {}                # id -> (text, metadata)
        self._id_map: dict = {}                  # faiss_id -> doc_id
        self._next_id: int = 0
        self._total_vectors: int = 0

    # ── 索引初始化 ──────────────────────────────────────────────

    def _create_index(self) -> object:
        """根据配置创建 FAISS 索引"""
        import faiss

        if self.config.metric == "ip":
            metric = faiss.METRIC_INNER_PRODUCT
        else:
            metric = faiss.METRIC_L2

        if self.config.index_type == "flat":
            logger.info(f"创建 IndexFlat 索引, dim={self._dim}")
            index = faiss.IndexFlat(self._dim, metric)
        elif self.config.index_type == "ivfpq":
            logger.info(
                f"创建 IndexIVFPQ 索引, dim={self._dim}, "
                f"nlist={self.config.nlist}, m={self.config.m}, "
                f"nbits={self.config.nbits}"
            )
            quantizer = faiss.IndexFlat(self._dim, metric)
            index = faiss.IndexIVFPQ(
                quantizer, self._dim, self.config.nlist,
                self.config.m, self.config.nbits, metric
            )
            index.nprobe = self.config.nprobe
            # IVFPQ 需要先训练
            index.train = lambda *args, **kwargs: None  # 延迟训练
        else:
            raise ValueError(f"不支持的索引类型: {self.config.index_type}")

        if self.config.use_gpu:
            try:
                res = faiss.StandardGpuResources()
                index = faiss.index_cpu_to_gpu(res, 0, index)
                logger.info("FAISS 已启用 GPU 加速")
            except Exception as e:
                logger.warning(f"GPU 初始化失败，回退到 CPU: {e}")

        return index

    @property
    def index(self) -> object:
        """延迟加载索引"""
        if self._index is None:
            if self._try_load():
                logger.info("从磁盘加载 FAISS 索引成功")
            else:
                self._index = self._create_index()
        return self._index

    def _try_load(self) -> bool:
        """尝试从磁盘加载索引"""
        index_path = getattr(settings, 'FAISS_INDEX_PATH', 'storage/faiss_index')
        index_file = os.path.join(index_path, 'index.faiss')
        meta_file = os.path.join(index_path, 'index.pkl')

        if not os.path.exists(index_file) or not os.path.exists(meta_file):
            return False

        try:
            import faiss
            self._index = faiss.read_index(index_file)
            with open(meta_file, 'rb') as f:
                meta = pickle.load(f)
            self._docstore = meta.get('docstore', {})
            self._id_map = meta.get('id_map', {})
            self._next_id = meta.get('next_id', 0)
            self._total_vectors = meta.get('total_vectors', 0)
            self._dim = meta.get('dim', self.config.dim)
            logger.info(
                f"已加载 FAISS 索引: {self._total_vectors} 个向量, "
                f"索引类型: {type(self._index).__name__}"
            )
            return True
        except Exception as e:
            logger.warning(f"加载 FAISS 索引失败: {e}")
            return False

    def save(self):
        """保存索引到磁盘"""
        index_path = getattr(settings, 'FAISS_INDEX_PATH', 'storage/faiss_index')
        os.makedirs(index_path, exist_ok=True)
        
        index_file = os.path.join(index_path, 'index.faiss')
        meta_file = os.path.join(index_path, 'index.pkl')

        import faiss
        # GPU -> CPU 转换
        index_to_save = self._index
        if self.config.use_gpu:
            index_to_save = faiss.index_gpu_to_cpu(self._index)

        faiss.write_index(index_to_save, index_file)
        
        with open(meta_file, 'wb') as f:
            pickle.dump({
                'docstore': self._docstore,
                'id_map': self._id_map,
                'next_id': self._next_id,
                'total_vectors': self._total_vectors,
                'dim': self._dim,
                'config': self.config,
            }, f)

        logger.info(f"FAISS 索引已保存: {self._total_vectors} 个向量")

    # ── 文档添加 ────────────────────────────────────────────────

    def add_documents(
        self,
        doc_ids: List[str],
        embeddings: List[np.ndarray],
        texts: List[str],
        metadatas: Optional[List[dict]] = None,
    ) -> int:
        """
        批量添加文档向量
        
        Args:
            doc_ids: 文档ID列表
            embeddings: 向量列表
            texts: 文本内容列表
            metadatas: 元数据列表
        
        Returns:
            成功添加的数量
        """
        if not doc_ids:
            return 0

        metadatas = metadatas or [{}] * len(doc_ids)
        vectors = np.array(embeddings).astype(np.float32)
        
        # 检查维度一致性
        if vectors.shape[1] != self._dim:
            logger.warning(
                f"向量维度不匹配: 期望 {self._dim}, 实际 {vectors.shape[1]}"
            )
            vectors = self._pad_or_truncate(vectors)

        # 如果索引类型是 IVFPQ 且未训练，用这批数据训练
        if self._need_training():
            self._train_index(vectors)

        # 分批添加
        start = 0
        added = 0
        batch_size = self.config.batch_size
        while start < len(doc_ids):
            end = min(start + batch_size, len(doc_ids))
            batch_vecs = vectors[start:end]
            batch_ids = doc_ids[start:end]
            batch_texts = texts[start:end]
            batch_meta = metadatas[start:end]

            # FAISS 添加
            faiss_ids = np.arange(
                self._next_id, self._next_id + len(batch_ids), dtype=np.int64
            )
            self.index.add_with_ids(batch_vecs, faiss_ids)

            # 更新元数据
            for i, doc_id in enumerate(batch_ids):
                fid = int(faiss_ids[i])
                self._docstore[doc_id] = {
                    'text': batch_texts[i],
                    'metadata': batch_meta[i],
                }
                self._id_map[fid] = doc_id

            self._next_id += len(batch_ids)
            self._total_vectors += len(batch_ids)
            added += len(batch_ids)
            start = end

        logger.info(f"批量添加 {added} 个向量, 总数: {self._total_vectors}")
        self.save()
        return added

    def incremental_add(
        self,
        doc_ids: List[str],
        embeddings: List[np.ndarray],
        texts: List[str],
        metadatas: Optional[List[dict]] = None,
    ) -> dict:
        """
        增量添加：先缓存，积攒到阈值后触发重建
        
        Returns:
            {"added": int, "rebuild": bool}
        """
        # 记录待处理项
        self._pending_ids.extend(doc_ids)
        self._pending_embeddings.extend(embeddings)
        self._pending_texts.extend(texts)
        if metadatas:
            self._pending_metadatas.extend(metadatas)
        else:
            self._pending_metadatas.extend([{}] * len(doc_ids))

        # 立即添加当前批次
        added = self.add_documents(
            doc_ids, embeddings, texts, metadatas
        )

        result = {
            "added": added,
            "total": self._total_vectors,
            "rebuild": False,
        }

        # 检查是否需要触发重建
        if self._total_vectors > 0 and \
           self._total_vectors % self.config.rebuild_threshold < added:
            logger.info(
                f"达到重建阈值 ({self.config.rebuild_threshold}), "
                f"触发索引重建"
            )
            self.rebuild_index()
            result["rebuild"] = True

        return result

    def _need_training(self) -> bool:
        """检查 IVFPQ 索引是否需要训练"""
        import faiss
        if self.config.index_type != "ivfpq":
            return False
        if isinstance(self._index, faiss.IndexIVFPQ):
            return not self._index.is_trained
        return False

    def _train_index(self, vectors: np.ndarray):
        """训练 IVFPQ 索引"""
        import faiss
        if isinstance(self._index, faiss.IndexIVFPQ):
            logger.info(f"训练 IVFPQ 索引, 使用 {len(vectors)} 个向量")
            self._index.train(vectors)
            logger.info("IVFPQ 索引训练完成")

    def _pad_or_truncate(self, vectors: np.ndarray) -> np.ndarray:
        """填充或截断向量以匹配期望维度"""
        if vectors.shape[1] < self._dim:
            pad = np.zeros((vectors.shape[0], self._dim - vectors.shape[1]))
            return np.concatenate([vectors, pad], axis=1)
        else:
            return vectors[:, :self._dim]

    # ── 搜索 ────────────────────────────────────────────────────

    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Tuple[str, float, str, dict]]:
        """
        搜索最相似的向量
        
        Args:
            query_vector: 查询向量 (ndarray, shape=(dim,))
            k: 返回结果数
        
        Returns:
            [(doc_id, score, text, metadata), ...]
        """
        if self._total_vectors == 0:
            return []

        query = np.array([query_vector]).astype(np.float32)
        distances, indices = self.index.search(query, k)

        results = []
        for i in range(len(indices[0])):
            idx = int(indices[0][i])
            if idx == -1:
                continue
            doc_id = self._id_map.get(idx)
            if doc_id and doc_id in self._docstore:
                entry = self._docstore[doc_id]
                results.append((
                    doc_id,
                    float(distances[0][i]),
                    entry.get('text', ''),
                    entry.get('metadata', {}),
                ))

        return results

    def search_with_filter(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        filter_fn=None,
    ) -> List[Tuple[str, float, str, dict]]:
        """
        带过滤条件的搜索（先搜索后过滤）
        
        Args:
            query_vector: 查询向量
            k: 返回结果数
            filter_fn: 过滤函数 (metadata) -> bool
        
        Returns:
            [(doc_id, score, text, metadata), ...]
        """
        # 多搜索一些，过滤后再截断
        search_k = min(k * 5, self._total_vectors)
        results = self.search(query_vector, k=search_k)
        
        if filter_fn:
            results = [r for r in results if filter_fn(r[3])]
        
        return results[:k]

    # ── 索引重建 ────────────────────────────────────────────────

    def rebuild_index(self):
        """重建 FAISS 索引（优化索引结构）"""
        if self._total_vectors == 0:
            logger.info("无向量需要重建")
            return

        logger.info(f"开始重建索引, 当前向量数: {self._total_vectors}")
        start_time = time.time()

        import faiss
        
        # 收集所有向量
        all_vectors = []
        all_ids = []
        for fid in sorted(self._id_map.keys()):
            doc_id = self._id_map[fid]
            # 从原索引中提取向量
            vec = np.zeros((1, self._dim), dtype=np.float32)
            try:
                self._index.reconstruct(int(fid), vec[0])
            except RuntimeError:
                # GPU 索引不支持 reconstruct，需要复制到 CPU
                cpu_index = faiss.index_gpu_to_cpu(self._index)
                cpu_index.reconstruct(int(fid), vec[0])
            all_vectors.append(vec)
            all_ids.append(fid)

        if not all_vectors:
            return

        vectors = np.concatenate(all_vectors, axis=0)

        # 创建新索引
        new_index = self._create_index()

        # 训练 IVFPQ
        if self.config.index_type == "ivfpq":
            new_index.train(vectors)

        # 添加向量
        new_index.add_with_ids(vectors, np.array(all_ids, dtype=np.int64))
        new_index.nprobe = self.config.nprobe

        self._index = new_index
        elapsed = time.time() - start_time

        logger.info(
            f"索引重建完成: {self._total_vectors} 个向量, "
            f"耗时 {elapsed:.2f} 秒"
        )
        self.save()

    # ── 删除 ────────────────────────────────────────────────────

    def delete_by_doc_id(self, doc_id: str) -> bool:
        """
        按文档ID删除向量（需要重建索引）
        
        Returns:
            是否成功
        """
        if doc_id not in self._docstore:
            logger.warning(f"文档 {doc_id} 不存在于索引中")
            return False

        # 找到对应的 FAISS ID
        fid_to_remove = None
        for fid, did in self._id_map.items():
            if did == doc_id:
                fid_to_remove = fid
                break

        if fid_to_remove is None:
            return False

        # 从 docstore 和 id_map 中移除
        del self._docstore[doc_id]
        del self._id_map[fid_to_remove]
        self._total_vectors -= 1

        # 如果向量数大于0，重建索引
        if self._total_vectors > 0:
            self.rebuild_index()
        else:
            # 重置索引
            self._index = self._create_index()
            self._next_id = 0
            self.save()

        logger.info(f"已删除文档 {doc_id}")
        return True

    # ── 统计 ────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """获取索引统计信息"""
        import faiss
        stats = {
            "total_vectors": self._total_vectors,
            "dimension": self._dim,
            "index_type": self.config.index_type,
            "metric": self.config.metric,
            "nlist": self.config.nlist,
            "nprobe": self.config.nprobe if self.config.index_type == "ivfpq" else None,
            "pending_count": len(self._pending_ids),
            "use_gpu": self.config.use_gpu,
        }

        if self._index is not None:
            if not self.config.use_gpu:
                index = self._index
            else:
                index = faiss.index_gpu_to_cpu(self._index)
            stats["total_index_size"] = index.ntotal
            stats["index_is_trained"] = index.is_trained if hasattr(index, 'is_trained') else True

        return stats


# 全局实例（使用默认配置）
faiss_index_manager = FaissIndexManager()