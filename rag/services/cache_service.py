# RAG 缓存服务
# 功能：多级缓存（内存+Redis），缓存检索结果和LLM响应
import time
import hashlib
import json
import logging
from typing import Optional, Any, Dict, List
from dataclasses import dataclass, field
from django.conf import settings
from django.core.cache import cache

logger = logging.getLogger(__name__)


@dataclass
class CacheStats:
    """缓存统计"""
    hits: int = 0
    misses: int = 0
    memory_hits: int = 0
    redis_hits: int = 0
    total_latency_ms: float = 0.0
    memory_size: int = 0

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / max(total, 1), 4)

    def avg_latency(self) -> float:
        total = self.hits + self.misses
        return round(self.total_latency_ms / max(total, 1), 2)


class MemoryCache:
    """内存缓存（LRU）"""
    
    def __init__(self, max_size: int = 1000, ttl: int = 300):
        self._cache: Dict[str, tuple] = {}
        self._max_size = max_size
        self._ttl = ttl  # 默认 5 分钟

    def get(self, key: str) -> Optional[Any]:
        if key not in self._cache:
            return None
        value, expiry = self._cache[key]
        if time.time() > expiry:
            del self._cache[key]
            return None
        # 更新访问时间（移到末尾）
        del self._cache[key]
        self._cache[key] = (value, expiry)
        return value

    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """设置缓存"""
        ttl = ttl or self._ttl
        expiry = time.time() + ttl
        
        # LRU 淘汰
        if len(self._cache) >= self._max_size:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[key] = (value, expiry)

    def delete(self, key: str):
        """删除缓存项"""
        self._cache.pop(key, None)

    def clear(self):
        """清空缓存"""
        self._cache.clear()

    def size(self) -> int:
        return len(self._cache)

    def keys(self) -> List[str]:
        now = time.time()
        return [
            k for k, (_, exp) in self._cache.items()
            if now <= exp
        ]


class RAGCacheService:
    """
    RAG 多级缓存服务
    
    缓存层级：
    L1: 内存缓存（高速，有限容量）
    L2: Redis 缓存（分布式，持久化）
    
    缓存类型：
    - embedding: 文本嵌入向量
    - search_result: 检索结果
    - llm_response: LLM 生成结果
    - rewritten_query: 改写后的查询
    """

    def __init__(self):
        # 各类型缓存使用独立的 LRU 缓存
        self._l1_caches = {
            "embedding": MemoryCache(max_size=2000, ttl=86400),    # 24h
            "search": MemoryCache(max_size=500, ttl=600),          # 10min
            "llm": MemoryCache(max_size=200, ttl=3600),            # 1h
            "query": MemoryCache(max_size=1000, ttl=1800),         # 30min
        }
        self._use_redis = self._check_redis()
        self._stats = CacheStats()

    def _check_redis(self) -> bool:
        """检查 Redis 是否可用"""
        try:
            cache.set("_health_check", 1, 1)
            return True
        except Exception:
            return False

    def _make_key(self, cache_type: str, *parts: str) -> str:
        """生成缓存键"""
        key_str = ":".join(str(p) for p in parts)
        return f"rag:{cache_type}:{hashlib.md5(key_str.encode()).hexdigest()}"

    # ── 核心 API ────────────────────────────────────────────────

    def get(
        self,
        cache_type: str,
        *key_parts: str,
    ) -> Optional[Any]:
        """
        从多级缓存中获取数据
        
        Args:
            cache_type: 缓存类型 (embedding|search|llm|query)
            key_parts: 缓存键组成部分
        
        Returns:
            缓存数据，未命中返回 None
        """
        start = time.time()
        key = self._make_key(cache_type, *key_parts)
        cache_type = cache_type.lower()

        # L1: 内存缓存
        l1 = self._l1_caches.get(cache_type)
        if l1:
            value = l1.get(key)
            if value is not None:
                self._stats.hits += 1
                self._stats.memory_hits += 1
                self._stats.total_latency_ms += (time.time() - start) * 1000
                # logger.debug(f"L1 缓存命中: {key}")
                return value

        # L2: Redis 缓存
        if self._use_redis:
            try:
                value = cache.get(key)
                if value is not None:
                    # 回填 L1
                    if l1:
                        l1.set(key, value)
                    self._stats.hits += 1
                    self._stats.redis_hits += 1
                    self._stats.total_latency_ms += (
                        (time.time() - start) * 1000
                    )
                    # logger.debug(f"L2 缓存命中: {key}")
                    return value
            except Exception as e:
                logger.debug(f"Redis 读取失败: {e}")

        self._stats.misses += 1
        self._stats.total_latency_ms += (time.time() - start) * 1000
        return None

    def set(
        self,
        cache_type: str,
        value: Any,
        *key_parts: str,
        ttl: Optional[int] = None,
    ):
        """
        写入多级缓存
        
        Args:
            cache_type: 缓存类型
            value: 要缓存的数据
            key_parts: 缓存键组成部分
            ttl: 过期时间（秒），None 使用默认值
        """
        key = self._make_key(cache_type, *key_parts)
        cache_type = cache_type.lower()

        # L1: 内存缓存
        l1 = self._l1_caches.get(cache_type)
        if l1:
            l1.set(key, value, ttl=ttl)

        # L2: Redis 缓存
        if self._use_redis:
            try:
                cache.set(key, value, timeout=ttl)
            except Exception as e:
                logger.debug(f"Redis 写入失败: {e}")

    def delete(self, cache_type: str, *key_parts: str):
        """从所有层级删除缓存"""
        key = self._make_key(cache_type, *key_parts)

        # L1
        l1 = self._l1_caches.get(cache_type.lower())
        if l1:
            l1.delete(key)

        # L2
        if self._use_redis:
            try:
                cache.delete(key)
            except Exception:
                pass

    def clear(self, cache_type: Optional[str] = None):
        """
        清空缓存
        
        Args:
            cache_type: 指定类型，None 表示清空所有
        """
        if cache_type:
            l1 = self._l1_caches.get(cache_type.lower())
            if l1:
                l1.clear()
            logger.info(f"已清空 {cache_type} 缓存")
        else:
            for l1 in self._l1_caches.values():
                l1.clear()
            logger.info("已清空所有缓存")

    # ── 专有 API ────────────────────────────────────────────────

    def cache_embedding(self, text: str, vector: list):
        """缓存文本的 embedding 向量"""
        self.set("embedding", vector, text)

    def get_embedding(self, text: str) -> Optional[list]:
        """获取缓存的 embedding 向量"""
        return self.get("embedding", text)

    def cache_search_result(self, query: str, results: list, k: int):
        """缓存检索结果"""
        self.set("search", results, query, str(k))

    def get_search_result(self, query: str, k: int) -> Optional[list]:
        """获取缓存的检索结果"""
        return self.get("search", query, str(k))

    def cache_llm_response(self, query: str, context_hash: str, response: str):
        """缓存 LLM 响应"""
        self.set("llm", response, query, context_hash)

    def get_llm_response(
        self, query: str, context_hash: str
    ) -> Optional[str]:
        """获取缓存的 LLM 响应"""
        return self.get("llm", query, context_hash)

    def cache_rewritten_query(
        self, original_query: str, rewritten: dict
    ):
        """缓存改写后的查询"""
        self.set("query", rewritten, original_query)

    def get_rewritten_query(self, original_query: str) -> Optional[dict]:
        """获取缓存的改写查询"""
        return self.get("query", original_query)

    # ── 缓存预热 ────────────────────────────────────────────────

    def warm_up_from_frequent_queries(
        self, queries: List[str], embed_fn, search_fn
    ):
        """
        根据历史高频查询预热缓存
        
        Args:
            queries: 高频查询列表
            embed_fn: embedding 函数
            search_fn: 检索函数
        """
        logger.info(f"开始缓存预热，{len(queries)} 个高频查询")
        start = time.time()

        for i, query in enumerate(queries):
            try:
                # 预热 embedding
                vector = embed_fn(query)
                self.cache_embedding(query, vector)

                # 预热检索结果
                results = search_fn(query, k=5)
                self.cache_search_result(query, results, k=5)

                if (i + 1) % 10 == 0:
                    logger.info(f"缓存预热进度: {i + 1}/{len(queries)}")
            except Exception as e:
                logger.warning(f"缓存预热失败 ({query[:50]}): {e}")

        elapsed = time.time() - start
        logger.info(
            f"缓存预热完成: {len(queries)} 个查询, "
            f"耗时 {elapsed:.2f} 秒"
        )

    # ── 统计 ────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """获取缓存统计"""
        self._stats.memory_size = sum(
            c.size() for c in self._l1_caches.values()
        )
        return {
            "status": "ok",
            "use_redis": self._use_redis,
            "hit_rate": self._stats.hit_rate(),
            "avg_latency_ms": self._stats.avg_latency(),
            "memory_size": self._stats.memory_size,
            "details": {
                "hits": self._stats.hits,
                "misses": self._stats.misses,
                "memory_hits": self._stats.memory_hits,
                "redis_hits": self._stats.redis_hits,
            },
            "l1_sizes": {
                k: v.size() for k, v in self._l1_caches.items()
            },
        }

    def reset_stats(self):
        """重置统计"""
        self._stats = CacheStats()


# 全局实例
rag_cache = RAGCacheService()