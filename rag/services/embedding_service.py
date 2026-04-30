# Embedding 微服务
# 功能：提供独立部署的 embedding 服务，支持缓存、批处理、并发控制
import time
import hashlib
import logging
import numpy as np
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from django.conf import settings
from django.core.cache import cache

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingResult:
    """Embedding 结果"""
    vector: np.ndarray
    text: str
    model: str
    dimension: int
    latency_ms: float
    cache_hit: bool = False


@dataclass
class EmbeddingBatchResult:
    """批量 Embedding 结果"""
    results: List[EmbeddingResult] = field(default_factory=list)
    total_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    cache_hits: int = 0
    total_tokens: int = 0


class EmbeddingMicroService:
    """
    Embedding 微服务
    
    特性：
    - 支持 OpenAI/HuggingFace 后端切换
    - 结果缓存（Redis + 内存 LRU）
    - 批量处理 + 并发控制
    - 请求队列（排队+限流）
    - 健康检查
    """

    def __init__(
        self,
        max_workers: int = 4,
        cache_ttl: int = 86400,       # 缓存 24 小时
        rate_limit_rps: float = 10.0,  # 每秒最多 10 个请求
    ):
        self._embeddings = None
        self._model_name = None
        self._max_workers = max_workers
        self._cache_ttl = cache_ttl
        self._rate_limit_rps = rate_limit_rps
        self._last_request_time = 0.0
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._total_requests = 0
        self._cache_hits = 0

    # ── 模型初始化 ──────────────────────────────────────────────

    def _get_embedding_model(self):
        """获取 embedding 模型（延迟加载）"""
        if self._embeddings is None:
            api_key = (
                getattr(settings, 'EMBEDDING_API_KEY', '')
                or getattr(settings, 'OPENAI_API_KEY', '')
            )
            base_url = (
                getattr(settings, 'EMBEDDING_BASE_URL', '')
                or getattr(settings, 'OPENAI_BASE_URL', '')
            )
            model = getattr(settings, 'EMBEDDING_MODEL', 'text-embedding-3-small')
            self._model_name = model

            # 判断使用哪种 embedding
            use_hf = getattr(settings, 'USE_HF_EMBEDDING', False)

            if use_hf:
                from langchain_huggingface import HuggingFaceEmbeddings
                logger.info(f"使用 HuggingFace Embedding: {model}")
                self._embeddings = HuggingFaceEmbeddings(
                    model_name=model,
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True},
                )
            else:
                from langchain_openai import OpenAIEmbeddings
                kwargs = {
                    "model": model,
                    "openai_api_key": api_key,
                }
                if base_url:
                    kwargs["base_url"] = base_url
                logger.info(f"使用 OpenAI Embedding: {model}")
                self._embeddings = OpenAIEmbeddings(**kwargs)

        return self._embeddings

    @property
    def model_name(self) -> str:
        """获取模型名称"""
        self._get_embedding_model()
        return self._model_name

    # ── 缓存 ────────────────────────────────────────────────────

    def _make_cache_key(self, text: str) -> str:
        """生成缓存键"""
        text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        return f"embedding:{self.model_name}:{text_hash}"

    def _get_from_cache(self, text: str) -> Optional[List[float]]:
        """从缓存获取 embedding"""
        try:
            key = self._make_cache_key(text)
            cached = cache.get(key)
            if cached is not None:
                self._cache_hits += 1
                return cached
        except Exception as e:
            logger.debug(f"缓存读取失败: {e}")
        return None

    def _set_to_cache(self, text: str, vector: List[float]):
        """写入缓存"""
        try:
            key = self._make_cache_key(text)
            cache.set(key, vector, self._cache_ttl)
        except Exception as e:
            logger.debug(f"缓存写入失败: {e}")

    # ── 限流 ────────────────────────────────────────────────────

    def _rate_limit(self):
        """简单的令牌桶限流"""
        now = time.time()
        min_interval = 1.0 / self._rate_limit_rps
        elapsed = now - self._last_request_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request_time = time.time()

    # ── 单文本 Embedding ────────────────────────────────────────

    def embed_query(self, text: str, use_cache: bool = True) -> EmbeddingResult:
        """
        对单条文本生成 embedding（带缓存）
        
        Args:
            text: 输入文本
            use_cache: 是否使用缓存
        
        Returns:
            EmbeddingResult
        """
        self._total_requests += 1

        # 1. 检查缓存
        if use_cache:
            cached = self._get_from_cache(text)
            if cached is not None:
                return EmbeddingResult(
                    vector=np.array(cached),
                    text=text,
                    model=self.model_name,
                    dimension=len(cached),
                    latency_ms=0.0,
                    cache_hit=True,
                )

        # 2. 限流
        self._rate_limit()

        # 3. 计算 embedding
        start = time.time()
        model = self._get_embedding_model()
        vector = model.embed_query(text)
        elapsed = (time.time() - start) * 1000

        # 4. 写入缓存
        if use_cache:
            self._set_to_cache(text, vector)

        return EmbeddingResult(
            vector=np.array(vector),
            text=text,
            model=self.model_name,
            dimension=len(vector),
            latency_ms=elapsed,
            cache_hit=False,
        )

    # ── 批量 Embedding ──────────────────────────────────────────

    def embed_documents(
        self,
        texts: List[str],
        use_cache: bool = True,
        batch_size: int = 10,
    ) -> EmbeddingBatchResult:
        """
        批量生成 embedding（带并发和缓存）
        
        Args:
            texts: 文本列表
            use_cache: 是否使用缓存
            batch_size: 每批大小
        
        Returns:
            EmbeddingBatchResult
        """
        if not texts:
            return EmbeddingBatchResult()

        total_start = time.time()
        results = []
        cache_hits = 0

        # 并发处理
        futures = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            for text in batch:
                future = self._executor.submit(
                    self.embed_query, text, use_cache
                )
                futures.append(future)

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if result.cache_hit:
                cache_hits += 1

        # 按原顺序排序
        text_to_result = {r.text: r for r in results}
        ordered_results = [text_to_result[t] for t in texts]

        total_elapsed = (time.time() - total_start) * 1000

        return EmbeddingBatchResult(
            results=ordered_results,
            total_latency_ms=total_elapsed,
            avg_latency_ms=(
                total_elapsed / len(texts) if texts else 0
            ),
            cache_hits=cache_hits,
            total_tokens=sum(len(t) for t in texts),
        )

    # ── 并发批处理 ──────────────────────────────────────────────

    def embed_with_queue(
        self,
        texts: List[str],
        priority: int = 0,
    ) -> EmbeddingBatchResult:
        """
        通过请求队列处理 embedding
        
        Args:
            texts: 文本列表
            priority: 优先级（0=普通, 1=高优先级）
        
        Returns:
            EmbeddingBatchResult
        """
        # 这里可以集成 Celery 任务队列
        # 目前先直接同步处理
        logger.info(
            f"队列处理 {len(texts)} 个文本, 优先级={priority}"
        )
        return self.embed_documents(texts)

    # ── 统计信息 ────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """获取服务统计"""
        return {
            "model": self.model_name,
            "total_requests": self._total_requests,
            "cache_hits": self._cache_hits,
            "cache_hit_rate": (
                round(self._cache_hits / max(self._total_requests, 1), 4)
            ),
            "max_workers": self._max_workers,
            "rate_limit_rps": self._rate_limit_rps,
            "cache_ttl": self._cache_ttl,
        }

    def health_check(self) -> dict:
        """健康检查"""
        status = {
            "service": "embedding",
            "model": self.model_name,
            "status": "unknown",
        }
        try:
            model = self._get_embedding_model()
            test_vec = model.embed_query("health check")
            status["status"] = "healthy"
            status["dimension"] = len(test_vec)
            status["latency_ms"] = 0  # 简化
        except Exception as e:
            status["status"] = "unhealthy"
            status["error"] = str(e)
        return status


# 全局实例
embedding_service = EmbeddingMicroService()