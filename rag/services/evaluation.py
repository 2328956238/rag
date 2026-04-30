# 向量检索评估模块
# 功能：召回率评估、对比实验（IndexFlatL2 vs IndexIVFPQ）、性能基准
import time
import logging
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
from django.conf import settings

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """评估结果"""
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mean_reciprocal_rank: float = 0.0
    precision_at_5: float = 0.0
    avg_search_time_ms: float = 0.0
    total_queries: int = 0
    index_type: str = ""
    index_params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "recall@1": round(self.recall_at_1, 4),
            "recall@3": round(self.recall_at_3, 4),
            "recall@5": round(self.recall_at_5, 4),
            "recall@10": round(self.recall_at_10, 4),
            "mrr": round(self.mean_reciprocal_rank, 4),
            "precision@5": round(self.precision_at_5, 4),
            "avg_search_time_ms": round(self.avg_search_time_ms, 2),
            "total_queries": self.total_queries,
            "index_type": self.index_type,
            "index_params": self.index_params,
        }


@dataclass
class ComparisonReport:
    """对比实验报告"""
    baseline: EvalResult = field(default_factory=EvalResult)
    candidate: EvalResult = field(default_factory=EvalResult)
    improvements: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "improvements": self.improvements,
            "summary": self._generate_summary(),
        }

    def _generate_summary(self) -> str:
        """生成对比总结"""
        lines = []
        metrics = [
            ("recall@1", "召回率@1"),
            ("recall@3", "召回率@3"),
            ("recall@10", "召回率@10"),
            ("avg_search_time_ms", "平均搜索时间(ms)"),
        ]
        for key, name in metrics:
            b_val = getattr(self.baseline, key, 0)
            c_val = getattr(self.candidate, key, 0)
            if b_val > 0:
                change = (c_val - b_val) / b_val * 100
                arrow = "↑" if change > 0 else "↓"
                lines.append(
                    f"  {name}: {b_val:.4f} → {c_val:.4f} ({arrow}{abs(change):.1f}%)"
                )
            else:
                lines.append(f"  {name}: {b_val:.4f} → {c_val:.4f}")
        return "\n".join(lines)


class RetrieverEvaluator:
    """
    检索器评估器
    
    功能：
    - 召回率@K 评估
    - MRR（平均倒数排名）评估
    - 精度@K 评估
    - 搜索延迟基准
    - IndexFlatL2 vs IndexIVFPQ 对比实验
    """

    def __init__(self):
        self._test_queries: List[dict] = []  # [{query, ground_truth_ids}]
        self._ground_truth: Dict[str, List[str]] = {}  # query -> [relevant_doc_ids]

    # ── 测试数据管理 ────────────────────────────────────────────

    def register_query(
        self, query: str, relevant_doc_ids: List[str]
    ):
        """注册一条测试查询及其相关文档ID"""
        self._test_queries.append({
            "query": query,
            "ground_truth_ids": relevant_doc_ids,
        })
        self._ground_truth[query] = relevant_doc_ids

    def register_queries_batch(
        self, queries: List[str], relevant_ids_list: List[List[str]]
    ):
        """批量注册测试查询"""
        for q, ids in zip(queries, relevant_ids_list):
            self.register_query(q, ids)

    def clear_test_data(self):
        """清空测试数据"""
        self._test_queries = []
        self._ground_truth = {}

    @property
    def test_queries(self) -> List[str]:
        return [q["query"] for q in self._test_queries]

    # ── 核心评估 ────────────────────────────────────────────────

    def evaluate(
        self,
        search_fn,
        k_values: Optional[List[int]] = None,
        query_embeddings: Optional[List[np.ndarray]] = None,
    ) -> EvalResult:
        """
        评估检索器性能
        
        Args:
            search_fn: 检索函数, signature: (query_vector, k) -> [(doc_id, score, ...)]
            k_values: 评估的 K 值列表
            query_embeddings: 预计算的查询向量（可选）
        
        Returns:
            EvalResult 评估结果
        """
        if k_values is None:
            k_values = [1, 3, 5, 10]

        if not self._test_queries:
            logger.warning("没有注册测试查询，跳过评估")
            return EvalResult()

        total_queries = len(self._test_queries)
        recalls = {k: [] for k in k_values}
        precisions = {k: [] for k in k_values}
        reciprocal_ranks = []
        search_times = []

        for i, entry in enumerate(self._test_queries):
            query = entry["query"]
            ground_truth = set(entry["ground_truth_ids"])

            if not ground_truth:
                continue

            # 执行搜索（计时）
            start = time.time()
            if query_embeddings and i < len(query_embeddings):
                results = search_fn(query_embeddings[i], k=max(k_values))
            else:
                results = search_fn(query, k=max(k_values))
            elapsed = (time.time() - start) * 1000  # ms
            search_times.append(elapsed)

            # 提取返回的 doc_ids
            retrieved_ids = []
            if results:
                if isinstance(results[0], tuple):
                    retrieved_ids = [r[0] for r in results]
                else:
                    retrieved_ids = [r.id for r in results]

            # 计算各 K 值的召回率和精度
            for k in k_values:
                retrieved_k = set(retrieved_ids[:k])
                if ground_truth:
                    hits = len(retrieved_k & ground_truth)
                    recalls[k].append(hits / len(ground_truth))
                    precisions[k].append(hits / k)

            # 计算 MRR
            for rank, rid in enumerate(retrieved_ids, 1):
                if rid in ground_truth:
                    reciprocal_ranks.append(1.0 / rank)
                    break
            else:
                reciprocal_ranks.append(0.0)

        # 汇总结果
        result = EvalResult(
            recall_at_1=np.mean(recalls[1]) if recalls[1] else 0,
            recall_at_3=np.mean(recalls[3]) if recalls[3] else 0,
            recall_at_5=np.mean(recalls[5]) if recalls[5] else 0,
            recall_at_10=np.mean(recalls[10]) if recalls[10] else 0,
            mean_reciprocal_rank=np.mean(reciprocal_ranks) if reciprocal_ranks else 0,
            precision_at_5=np.mean(precisions[5]) if precisions[5] else 0,
            avg_search_time_ms=np.mean(search_times) if search_times else 0,
            total_queries=total_queries,
        )

        logger.info(
            f"评估完成: "
            f"R@1={result.recall_at_1:.4f}, "
            f"R@3={result.recall_at_3:.4f}, "
            f"R@10={result.recall_at_10:.4f}, "
            f"MRR={result.mean_reciprocal_rank:.4f}, "
            f"avg_time={result.avg_search_time_ms:.2f}ms"
        )

        return result

    # ── 对比实验 ────────────────────────────────────────────────

    def compare_index_types(
        self,
        flat_search_fn,
        ivfpq_search_fn,
        k_values: Optional[List[int]] = None,
        query_embeddings: Optional[List[np.ndarray]] = None,
        flat_label: str = "IndexFlatL2",
        ivfpq_label: str = "IndexIVFPQ",
    ) -> ComparisonReport:
        """
        对比 IndexFlatL2 与 IndexIVFPQ 的性能
        
        Args:
            flat_search_fn: IndexFlatL2 检索函数
            ivfpq_search_fn: IndexIVFPQ 检索函数
            k_values: 评估 K 值
            query_embeddings: 预计算查询向量
        
        Returns:
            ComparisonReport 对比报告
        """
        logger.info(f"开始对比实验: {flat_label} vs {ivfpq_label}")

        baseline = self.evaluate(flat_search_fn, k_values, query_embeddings)
        baseline.index_type = flat_label

        candidate = self.evaluate(ivfpq_search_fn, k_values, query_embeddings)
        candidate.index_type = ivfpq_label

        # 计算改进幅度
        improvements = {}
        metrics = [
            "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10",
            "mean_reciprocal_rank", "precision_at_5", "avg_search_time_ms",
        ]
        for metric in metrics:
            b_val = getattr(baseline, metric, 0)
            c_val = getattr(candidate, metric, 0)
            if b_val and b_val != 0:
                change = (c_val - b_val) / b_val * 100
                improvements[metric] = round(change, 2)
            else:
                improvements[metric] = None

        report = ComparisonReport(
            baseline=baseline,
            candidate=candidate,
            improvements=improvements,
        )

        logger.info(f"\n{'='*50}")
        logger.info(f"对比实验报告")
        logger.info(f"{'='*50}")
        logger.info(f"基线 ({flat_label}):")
        logger.info(f"  R@3={baseline.recall_at_3:.4f}, "
                     f"R@10={baseline.recall_at_10:.4f}, "
                     f"MRR={baseline.mean_reciprocal_rank:.4f}, "
                     f"延迟={baseline.avg_search_time_ms:.2f}ms")
        logger.info(f"候选 ({ivfpq_label}):")
        logger.info(f"  R@3={candidate.recall_at_3:.4f}, "
                     f"R@10={candidate.recall_at_10:.4f}, "
                     f"MRR={candidate.mean_reciprocal_rank:.4f}, "
                     f"延迟={candidate.avg_search_time_ms:.2f}ms")
        logger.info(f"速度提升: "
                     f"{improvements.get('avg_search_time_ms', 0):.1f}%")
        logger.info(f"{'='*50}")

        return report

    # ── 参数扫描 ────────────────────────────────────────────────

    def scan_nprobe(
        self,
        search_fn_builder,
        nprobe_values: Optional[List[int]] = None,
    ) -> Dict[int, EvalResult]:
        """
        扫描 nprobe 参数对性能的影响
        
        Args:
            search_fn_builder: 函数 (nprobe) -> search_fn
            nprobe_values: 要测试的 nprobe 值列表
        
        Returns:
            {nprobe: EvalResult}
        """
        if nprobe_values is None:
            nprobe_values = [1, 5, 10, 20, 50, 100]

        results = {}
        for nprobe in nprobe_values:
            logger.info(f"测试 nprobe={nprobe}")
            search_fn = search_fn_builder(nprobe)
            result = self.evaluate(search_fn)
            result.index_params = {"nprobe": nprobe}
            results[nprobe] = result

            logger.info(
                f"  nprobe={nprobe}: "
                f"R@10={result.recall_at_10:.4f}, "
                f"延迟={result.avg_search_time_ms:.2f}ms"
            )

        return results

    def scan_nlist(
        self,
        search_fn_builder,
        nlist_values: Optional[List[int]] = None,
    ) -> Dict[int, EvalResult]:
        """
        扫描 nlist 参数对性能的影响
        
        Args:
            search_fn_builder: 函数 (nlist) -> search_fn
            nlist_values: 要测试的 nlist 值列表
        
        Returns:
            {nlist: EvalResult}
        """
        if nlist_values is None:
            nlist_values = [50, 100, 200, 500]

        results = {}
        for nlist in nlist_values:
            logger.info(f"测试 nlist={nlist}")
            search_fn = search_fn_builder(nlist)
            result = self.evaluate(search_fn)
            result.index_params = {"nlist": nlist}
            results[nlist] = result

        return results

    # ── 从真实文档自动生成测试集 ─────────────────────────────────

    def build_test_set_from_documents(
        self,
        documents: List[Any],
        sample_ratio: float = 0.2,
        max_queries: int = 50,
    ) -> int:
        """
        从已有文档自动构建测试集
        
        策略：将文档内容截取前 N 个字符作为查询，整篇文档作为 ground truth
        
        Args:
            documents: Document 对象列表
            sample_ratio: 采样比例
            max_queries: 最多生成的查询数
        
        Returns:
            生成的测试查询数
        """
        import random
        sampled = random.sample(
            documents,
            min(int(len(documents) * sample_ratio), max_queries, len(documents))
        )

        count = 0
        for doc in sampled:
            content = doc.page_content
            if len(content) < 50:
                continue

            # 从文档中提取查询（取前 100 字）
            query = content[:100].strip()
            doc_id = doc.metadata.get("doc_id", str(id(doc)))

            self.register_query(query, [doc_id])
            count += 1

        logger.info(f"从 {len(documents)} 个文档生成 {count} 条测试查询")
        return count


# 全局实例
evaluator = RetrieverEvaluator()


# ── 便捷函数 ────────────────────────────────────────────────────

def create_test_set_from_db(max_queries: int = 30) -> int:
    """
    从数据库中已有的文档块自动生成测试集
    
    Args:
        max_queries: 最多生成的查询数
    
    Returns:
        生成的测试查询数
    """
    try:
        from rag.models import DocumentChunk
        chunks = DocumentChunk.objects.filter(
            document__status='ready'
        ).order_by('?')[:max_queries * 5]  # 多取一些用于采样

        # 转换为 Document 对象
        from langchain_core.documents import Document
        documents = [
            Document(
                page_content=chunk.content,
                metadata={
                    "doc_id": str(chunk.document_id),
                    "chunk_index": chunk.chunk_index,
                }
            )
            for chunk in chunks
        ]
        return evaluator.build_test_set_from_documents(
            documents, sample_ratio=1.0, max_queries=max_queries
        )
    except Exception as e:
        logger.warning(f"从数据库创建测试集失败: {e}")
        return 0


def run_comparison_experiment(k: int = 5) -> ComparisonReport:
    """
    运行 IndexFlatL2 vs IndexIVFPQ 对比实验（便捷函数）
    
    Args:
        k: 默认检索数量
    
    Returns:
        对比报告
    """
    from rag.services.faiss_index_manager import faiss_index_manager

    # 创建两个不同配置的管理器
    from rag.services.faiss_index_manager import FaissIndexConfig
    
    # IndexFlatL2 基线
    flat_config = FaissIndexConfig(index_type="flat")
    flat_manager = FaissIndexManager(config=flat_config)
    
    # IndexIVFPQ 候选
    ivfpq_config = FaissIndexConfig(
        index_type="ivfpq",
        nlist=100,
        nprobe=10,
        m=64,
        nbits=8,
    )
    ivfpq_manager = FaissIndexManager(config=ivfpq_config)

    # 确认已经有测试数据
    if not evaluator.test_queries:
        count = create_test_set_from_db(max_queries=30)
        if count == 0:
            logger.error("没有测试数据，请先上传文档或手动注册测试查询")
            return ComparisonReport()

    def flat_search(query_vec, k=k):
        return flat_manager.search(query_vec, k=k)

    def ivfpq_search(query_vec, k=k):
        return ivfpq_manager.search(query_vec, k=k)

    return evaluator.compare_index_types(
        flat_search_fn=flat_search,
        ivfpq_search_fn=ivfpq_search,
        k_values=[1, 3, 5, 10],
    )