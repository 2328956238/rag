# RAG 全链路可观测性（OpenTelemetry）
# 5 环节追踪：Embedding → 检索 → 排序 → Prompt拼接 → LLM生成
import time
import uuid
import json
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from contextlib import contextmanager
from functools import wraps
from datetime import datetime

logger = logging.getLogger(__name__)

# 尝试导入 OpenTelemetry
try:
    from opentelemetry import trace
    from opentelemetry.trace import Span, SpanKind, Status, StatusCode
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.resources import Resource, SERVICE_NAME
    HAVE_OPENTELEMETRY = True
except ImportError:
    HAVE_OPENTELEMETRY = False
    logger.warning("OpenTelemetry 未安装，将使用日志模拟追踪")


# ── 数据模型 ────────────────────────────────────────────────────

@dataclass
class SpanEvent:
    """追踪事件"""
    name: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    attributes: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0


@dataclass
class RAGTrace:
    """RAG 全链路追踪数据"""
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    query: str = ""
    
    # 5 个环节的耗时（毫秒）
    embedding_time_ms: float = 0.0
    retrieval_time_ms: float = 0.0
    reranking_time_ms: float = 0.0
    prompt_build_time_ms: float = 0.0
    llm_time_ms: float = 0.0
    
    total_time_ms: float = 0.0
    
    # 详细信息
    embedding_model: str = ""
    vector_store_type: str = ""
    retrieved_count: int = 0
    prompt_length: int = 0
    llm_model: str = ""
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    cache_hit: bool = False
    rewritten_query: str = ""
    
    # 事件列表
    events: List[SpanEvent] = field(default_factory=list)
    
    # OpenTelemetry Span
    _otel_span = None

    def add_event(self, name: str, attributes: dict = None, duration_ms: float = 0.0):
        """添加追踪事件"""
        event = SpanEvent(
            name=name,
            attributes=attributes or {},
            duration_ms=duration_ms,
        )
        self.events.append(event)

    def to_dict(self) -> dict:
        """转换为可序列化的字典"""
        return {
            "trace_id": self.trace_id,
            "query": self.query[:200],  # 截断长查询
            "timing_ms": {
                "embedding": round(self.embedding_time_ms, 2),
                "retrieval": round(self.retrieval_time_ms, 2),
                "reranking": round(self.reranking_time_ms, 2),
                "prompt_build": round(self.prompt_build_time_ms, 2),
                "llm": round(self.llm_time_ms, 2),
                "total": round(self.total_time_ms, 2),
            },
            "details": {
                "embedding_model": self.embedding_model,
                "vector_store_type": self.vector_store_type,
                "retrieved_count": self.retrieved_count,
                "prompt_length": self.prompt_length,
                "llm_model": self.llm_model,
                "llm_tokens": {
                    "input": self.llm_input_tokens,
                    "output": self.llm_output_tokens,
                },
                "cache_hit": self.cache_hit,
                "rewritten": bool(self.rewritten_query),
            },
            "events": [
                {
                    "name": e.name,
                    "timestamp": e.timestamp,
                    "duration_ms": round(e.duration_ms, 2),
                    "attributes": e.attributes,
                }
                for e in self.events
            ],
        }


# ── OpenTelemetry 初始化 ───────────────────────────────────────

class RAGTracer:
    """
    RAG 全链路追踪器
    
    使用 OpenTelemetry 追踪 RAG 的 5 个关键环节：
    1. Embedding - 文本向量化
    2. Retrieval - 向量检索
    3. Reranking - 结果重排序
    4. Prompt Building - 提示词构建
    5. LLM Generation - 大模型生成
    """

    def __init__(
        self,
        service_name: str = "rag-service",
        otlp_endpoint: Optional[str] = None,
        sample_rate: float = 1.0,  # 采样率 0-1
    ):
        self._service_name = service_name
        self._otlp_endpoint = otlp_endpoint
        self._sample_rate = sample_rate
        self._tracer = None
        self._traces: List[RAGTrace] = []  # 保留最近的追踪记录
        self._max_traces = 1000

        if HAVE_OPENTELEMETRY:
            self._init_otel()
        else:
            logger.info(
                "OpenTelemetry SDK 未安装，使用本地日志追踪。"
                "安装: pip install opentelemetry-api opentelemetry-sdk "
                "opentelemetry-exporter-otlp-proto-http"
            )

    def _init_otel(self):
        """初始化 OpenTelemetry"""
        try:
            resource = Resource.create({
                SERVICE_NAME: self._service_name,
            })
            provider = TracerProvider(resource=resource)

            # OTLP Exporter
            if self._otlp_endpoint:
                exporter = OTLPSpanExporter(endpoint=self._otlp_endpoint)
                processor = BatchSpanProcessor(exporter)
                provider.add_span_processor(processor)

            trace.set_tracer_provider(provider)
            self._tracer = trace.get_tracer(__name__)
            logger.info(
                f"OpenTelemetry 初始化成功, "
                f"endpoint={self._otlp_endpoint or '(local)'}"
            )
        except Exception as e:
            logger.warning(f"OpenTelemetry 初始化失败: {e}")

    # ── 追踪创建 ────────────────────────────────────────────────

    @contextmanager
    def trace_rag(self, query: str):
        """
        RAG 全链路追踪上下文管理器
        
        用法:
            with tracer.trace_rag("用户问题") as trace:
                # ... RAG 各环节
                trace.retrieval_time_ms = elapsed
        """
        should_sample = hash(query) % 1000 < self._sample_rate * 1000
        if not should_sample:
            # 未采样，返回一个空操作 trace
            yield RAGTrace(query=query)
            return

        rag_trace = RAGTrace(query=query)
        start_time = time.time()

        # OpenTelemetry Span
        if self._tracer:
            otel_span = self._tracer.start_span(
                f"rag_query",
                kind=SpanKind.SERVER,
                attributes={
                    "query": query[:500],
                },
            )
            rag_trace._otel_span = otel_span
            ctx = trace.set_span_in_context(otel_span)
            token = trace.use_span(otel_span, end_on_exit=False)
        else:
            ctx = None
            token = None

        try:
            yield rag_trace
        except Exception as e:
            rag_trace.add_event("error", {"error": str(e)})
            if otel_span:
                otel_span.set_status(
                    Status(StatusCode.ERROR, str(e))
                )
            raise
        finally:
            rag_trace.total_time_ms = (
                time.time() - start_time
            ) * 1000

            # 记录到本地
            self._traces.append(rag_trace)
            if len(self._traces) > self._max_traces:
                self._traces.pop(0)

            # 关闭 OpenTelemetry Span
            if rag_trace._otel_span:
                rag_trace._otel_span.set_attribute(
                    "total_time_ms", rag_trace.total_time_ms
                )
                rag_trace._otel_span.set_attribute(
                    "embedding_time_ms", rag_trace.embedding_time_ms
                )
                rag_trace._otel_span.set_attribute(
                    "retrieval_time_ms", rag_trace.retrieval_time_ms
                )
                rag_trace._otel_span.set_attribute(
                    "reranking_time_ms", rag_trace.reranking_time_ms
                )
                rag_trace._otel_span.set_attribute(
                    "prompt_build_time_ms", rag_trace.prompt_build_time_ms
                )
                rag_trace._otel_span.set_attribute(
                    "llm_time_ms", rag_trace.llm_time_ms
                )
                rag_trace._otel_span.set_attribute(
                    "retrieved_count", rag_trace.retrieved_count
                )
                rag_trace._otel_span.end()

            if token:
                token = None

    # ── 环节追踪装饰器 ──────────────────────────────────────────

    def trace_step(self, step_name: str):
        """
        追踪 RAG 单个环节的装饰器
        
        用法:
            @tracer.trace_step("embedding")
            def embed(text): ...
        """
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                start = time.time()
                try:
                    result = func(*args, **kwargs)
                    elapsed = (time.time() - start) * 1000
                    logger.debug(
                        f"[RAG Trace] {step_name} 完成: "
                        f"{elapsed:.2f}ms"
                    )
                    return result
                except Exception as e:
                    elapsed = (time.time() - start) * 1000
                    logger.error(
                        f"[RAG Trace] {step_name} 失败: "
                        f"{elapsed:.2f}ms, error={e}"
                    )
                    raise
            return wrapper
        return decorator

    # ── 工具方法 ────────────────────────────────────────────────

    def get_recent_traces(
        self, limit: int = 20, slow_threshold_ms: float = 0
    ) -> List[dict]:
        """
        获取最近的追踪记录
        
        Args:
            limit: 返回条数
            slow_threshold_ms: 慢查询阈值，只返回超过该阈值的
        
        Returns:
            trace 字典列表
        """
        traces = reversed(self._traces)  # 最新的在前
        result = []
        for t in traces:
            if slow_threshold_ms and t.total_time_ms < slow_threshold_ms:
                continue
            result.append(t.to_dict())
            if len(result) >= limit:
                break
        return result

    def get_slow_traces(
        self, threshold_ms: float = 5000, limit: int = 10
    ) -> List[dict]:
        """获取慢查询追踪"""
        return self.get_recent_traces(
            limit=limit, slow_threshold_ms=threshold_ms
        )

    def get_summary(self) -> dict:
        """获取追踪摘要"""
        if not self._traces:
            return {"total_queries": 0}

        times = [
            t.total_time_ms for t in self._traces
        ]
        embeddings = [
            t.embedding_time_ms for t in self._traces
        ]
        retrievals = [
            t.retrieval_time_ms for t in self._traces
        ]
        llm_times = [
            t.llm_time_ms for t in self._traces
        ]

        return {
            "total_queries": len(self._traces),
            "avg_total_ms": round(sum(times) / len(times), 2),
            "p50_ms": round(sorted(times)[len(times) // 2], 2),
            "p95_ms": round(
                sorted(times)[int(len(times) * 0.95)], 2
            ),
            "p99_ms": round(
                sorted(times)[int(len(times) * 0.99)], 2
            ),
            "avg_by_step_ms": {
                "embedding": round(
                    sum(embeddings) / len(embeddings), 2
                ),
                "retrieval": round(
                    sum(retrievals) / len(retrievals), 2
                ),
                "llm": round(
                    sum(llm_times) / len(llm_times), 2
                ),
            },
            "slow_query_count": sum(
                1 for t in times if t > 5000
            ),
        }


# ── 全局实例 ────────────────────────────────────────────────────

rag_tracer = RAGTracer()


# ── 便捷工具函数 ────────────────────────────────────────────────

def format_trace_report(traces: List[dict]) -> str:
    """
    格式化追踪报告为可读字符串
    
    Args:
        traces: get_recent_traces 返回的结果
    
    Returns:
        格式化报告
    """
    if not traces:
        return "暂无追踪数据"

    lines = [
        "=" * 60,
        "RAG 全链路追踪报告",
        "=" * 60,
    ]

    for t in traces:
        timing = t.get("timing_ms", {})
        details = t.get("details", {})

        lines.append(f"\nTrace ID: {t['trace_id'][:8]}...")
        lines.append(f"Query: {t['query'][:80]}")
        lines.append(
            f"总耗时: {timing.get('total', 0):.1f}ms | "
            f"Embedding: {timing.get('embedding', 0):.1f}ms | "
            f"检索: {timing.get('retrieval', 0):.1f}ms | "
            f"重排序: {timing.get('reranking', 0):.1f}ms | "
            f"Prompt构建: {timing.get('prompt_build', 0):.1f}ms | "
            f"LLM: {timing.get('llm', 0):.1f}ms"
        )
        lines.append(
            f"检索文档数: {details.get('retrieved_count', 0)} | "
            f"LLM模型: {details.get('llm_model', 'N/A')} | "
            f"Token: I={details.get('llm_tokens', {}).get('input', '?')}"
            f" O={details.get('llm_tokens', {}).get('output', '?')}"
        )

        # 事件详情
        events = t.get("events", [])
        for e in events:
            lines.append(
                f"  ├── {e['name']}: {e['duration_ms']:.1f}ms"
            )

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


def report_slow_queries(
    threshold_ms: float = 3000, limit: int = 5
) -> str:
    """
    生成慢查询报告
    
    Args:
        threshold_ms: 慢查询阈值（毫秒）
        limit: 返回条数
    
    Returns:
        慢查询报告
    """
    slow = rag_tracer.get_slow_traces(
        threshold_ms=threshold_ms, limit=limit
    )
    summary = rag_tracer.get_summary()

    lines = [
        "=" * 60,
        f"慢查询报告（>{threshold_ms}ms）",
        "=" * 60,
        f"总查询数: {summary.get('total_queries', 0)}",
        f"平均耗时: {summary.get('avg_total_ms', 0)}ms",
        f"P95耗时: {summary.get('p95_ms', 0)}ms",
        f"P99耗时: {summary.get('p99_ms', 0)}ms",
        f"慢查询数: {summary.get('slow_query_count', 0)}",
        "-" * 60,
    ]

    for t in slow:
        timing = t.get("timing_ms", {})
        lines.append(
            f"\n[{t['trace_id'][:8]}] {t['query'][:60]}"
        )
        lines.append(
            f"  总耗时: {timing.get('total', 0):.1f}ms "
            f"(检索: {timing.get('retrieval', 0):.1f}ms, "
            f"LLM: {timing.get('llm', 0):.1f}ms)"
        )

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)