# LLM 服务
# 功能：基于检索增强生成答案（RAG）
# 集成：全链路追踪、Query改写、缓存、重排序
import hashlib
import logging
from typing import List, Optional
from django.conf import settings

logger = logging.getLogger(__name__)


class LLMService:
    """
    LLM 问答服务 - 使用 RAG（检索增强生成）模式
    
    增强特性：
    - 全链路 OpenTelemetry 追踪（5环节）
    - Query 改写优化
    - 多级缓存（检索结果+LLM响应）
    - MMR 混合检索
    """

    def __init__(self):
        self._llm = None
        self._prompt = None

    @property
    def llm(self):
        """获取 GPT 模型（延迟加载）"""
        if self._llm is None:
            from langchain_openai import ChatOpenAI

            llm_kwargs = {
                "model": settings.OPENAI_MODEL,
                "api_key": settings.OPENAI_API_KEY,
                "temperature": 0.7,
                "max_tokens": 20000,
            }
            openai_base_url = getattr(settings, 'OPENAI_BASE_URL', '')
            if openai_base_url:
                llm_kwargs["base_url"] = openai_base_url

            self._llm = ChatOpenAI(**llm_kwargs)
        return self._llm

    @property
    def prompt(self):
        """获取提示词模板（延迟加载）"""
        if self._prompt is None:
            from langchain_core.prompts import PromptTemplate

            prompt_template = """你是一个专业的知识库助手。请根据以下参考文档回答用户的问题。

参考文档：
{context}

用户问题：{question}

回答要求：
1. 用自然流畅的语言回答，像专家在面对面解释一样，不要生硬地照搬文档原文
2. 先给出直接答案，再补充细节和背景说明
3. 适当使用列表、加粗等格式让回答更易读
4. 如果参考文档之间有矛盾或互补，要综合分析后给出统一结论
5. 如果文档中没有相关信息，请说"根据当前知识库，没有找到相关信息"

回答"""

            self._prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
        return self._prompt

    # ── 辅助方法 ────────────────────────────────────────────────

    def _make_context_hash(self, docs) -> str:
        """生成文档上下文的哈希值（用于缓存键）"""
        content = "".join(
            d.page_content[:100] for d in docs
        )
        return hashlib.md5(content.encode()).hexdigest()[:16]

    # ── 核心 RAG 流程（含追踪） ─────────────────────────────────

    def answer_with_rag(
        self,
        query: str,
        retrieved_docs,
        trace=None,
    ) -> dict:
        """
        基于 RAG 模式回答问题（含全链路追踪）
        
        Args:
            query: 用户查询
            retrieved_docs: 检索到的文档列表
            trace: RAGTrace 对象（用于追踪）
        
        Returns:
            {"answer": str, "sources": list, ...}
        """
        # ── 环节4: Prompt 拼接 ──
        if trace:
            prompt_start = __import__('time').time()

        context = "\n\n".join([
            f"文档{i+1}:\n{doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
        ])

        final_prompt = self.prompt.format(
            context=context, question=query
        )

        if trace:
            trace.prompt_build_time_ms = (
                __import__('time').time() - prompt_start
            ) * 1000
            trace.prompt_length = len(final_prompt)
            trace.add_event(
                "prompt_build",
                {"prompt_length": len(final_prompt)},
                trace.prompt_build_time_ms,
            )

        # ── 环节5: LLM 生成 ──
        if trace:
            llm_start = __import__('time').time()

        response = self.llm.invoke(final_prompt)

        if trace:
            trace.llm_time_ms = (
                __import__('time').time() - llm_start
            ) * 1000
            trace.llm_model = settings.OPENAI_MODEL
            # 估算 token 数（粗略）
            trace.llm_input_tokens = len(final_prompt) // 4
            trace.llm_output_tokens = len(response.content) // 4
            trace.add_event(
                "llm_generation",
                {
                    "model": settings.OPENAI_MODEL,
                    "input_tokens": trace.llm_input_tokens,
                    "output_tokens": trace.llm_output_tokens,
                },
                trace.llm_time_ms,
            )

        # 来源信息
        sources = []
        for doc in retrieved_docs:
            content_preview = (
                doc.page_content[:200] + "..."
                if len(doc.page_content) > 200
                else doc.page_content
            )
            source_info = {
                "content": content_preview,
                "doc_id": doc.metadata.get("doc_id", "unknown"),
            }
            if source_info not in sources:
                sources.append(source_info)

        return {
            "answer": response.content,
            "sources": sources,
            "docs_count": len(retrieved_docs),
        }

    # ── 增强 RAG（含改写+缓存+追踪） ───────────────────────────

    def enhanced_rag(
        self,
        query: str,
        search_fn,
        k: int = 3,
        use_cache: bool = True,
        use_rewrite: bool = True,
        use_mmr: bool = False,
    ) -> dict:
        """
        增强版 RAG 问答
        
        流程：
        1. Query 改写（提升检索效果）
        2. 缓存检查（检索结果 + LLM 响应）
        3. 向量检索（支持 MMR 混合检索）
        4. 重排序（按分数）
        5. Prompt 拼接
        6. LLM 生成
        
        Args:
            query: 用户查询
            search_fn: 检索函数
            k: 检索文档数
            use_cache: 是否使用缓存
            use_rewrite: 是否使用查询改写
            use_mmr: 是否使用 MMR 混合检索
        
        Returns:
            dict: 包含 answer, sources, trace_data 等
        """
        from rag.services.tracing import rag_tracer
        from rag.services.cache_service import rag_cache
        from rag.services.query_rewriter import query_rewriter

        # 启动全链路追踪
        with rag_tracer.trace_rag(query) as trace:
            trace.llm_model = settings.OPENAI_MODEL
            trace.vector_store_type = getattr(
                settings, 'VECTOR_STORE_TYPE', 'chroma'
            )

            # ── 环节0: Query 改写 ──
            if use_rewrite:
                # 检查缓存
                cached_rewrite = None
                if use_cache:
                    cached_rewrite = rag_cache.get_rewritten_query(query)

                if cached_rewrite:
                    rewritten = cached_rewrite
                    trace.rewritten_query = rewritten.get("rewritten", "")
                else:
                    rewrite_start = __import__('time').time()
                    rewritten_result = query_rewriter.rewrite(query)
                    trace.rewritten_query = rewritten_result.rewritten
                    trace.add_event(
                        "query_rewrite",
                        {
                            "original": query[:100],
                            "rewritten": rewritten_result.rewritten[:100],
                            "strategy": rewritten_result.strategy,
                        },
                        (__import__('time').time() - rewrite_start) * 1000,
                    )
                    # 缓存改写结果
                    if use_cache:
                        rag_cache.cache_rewritten_query(
                            query,
                            {
                                "rewritten": rewritten_result.rewritten,
                                "strategy": rewritten_result.strategy,
                            },
                        )

                # 使用改写后的查询进行检索
                search_queries = query_rewriter.get_sub_queries(query)
                actual_query = search_queries[0]
                trace.add_event(
                    "search_queries",
                    {"queries": search_queries[:3]},
                )
            else:
                actual_query = query

            # ── 环节1: Embedding ──（检索函数内部完成）
            # ── 环节2: 检索 ──
            # 检查缓存
            cached_results = None
            if use_cache:
                cached_results = rag_cache.get_search_result(
                    actual_query, k
                )

            if cached_results is not None:
                retrieved_docs = cached_results
                trace.cache_hit = True
                trace.add_event("cache_hit", {"type": "search_result"})
                logger.debug("检索结果缓存命中")
            else:
                if use_mmr:
                    from rag.services.vector_service import vector_service

                    hybrid_results = vector_service.hybrid_search(
                        actual_query, k=k,
                        mmr_kwargs={"lambda_mult": 0.5},
                    )
                    # 转换为 Document 对象
                    retrieved_docs = self._convert_to_docs(
                        hybrid_results
                    )
                else:
                    retrieved_docs = search_fn(actual_query, k=k)

                # 缓存检索结果
                if use_cache and retrieved_docs:
                    rag_cache.cache_search_result(
                        actual_query, retrieved_docs, k
                    )

            trace.retrieved_count = len(retrieved_docs)

            # ── 环节3: 重排序 ──
            rerank_start = __import__('time').time()

            if len(retrieved_docs) > 1:
                try:
                    retrieved_docs = self._rerank(
                        actual_query, retrieved_docs
                    )
                except Exception as e:
                    logger.warning(f"重排序失败，使用原始排序: {e}")

            trace.reranking_time_ms = (
                __import__('time').time() - rerank_start
            ) * 1000
            trace.add_event(
                "reranking",
                {"docs_count": len(retrieved_docs)},
                trace.reranking_time_ms,
            )

            # ── 环节4+5: Prompt 拼接 → LLM 生成 ──
            result = self.answer_with_rag(
                actual_query, retrieved_docs, trace=trace
            )

            # 缓存 LLM 响应（根据上下文哈希）
            if use_cache and retrieved_docs:
                context_hash = self._make_context_hash(retrieved_docs)
                cached_response = rag_cache.get_llm_response(
                    actual_query, context_hash
                )
                if cached_response is None:
                    rag_cache.cache_llm_response(
                        actual_query,
                        context_hash,
                        result["answer"],
                    )

        return result

    def _convert_to_docs(self, hybrid_results) -> List:
        """将 hybrid_search 结果转换为 Document 对象"""
        from langchain_core.documents import Document

        docs = []
        for r in hybrid_results:
            doc = Document(
                page_content=r.content,
                metadata={
                    "doc_id": r.doc_id,
                    "score": r.score,
                    "rank": r.rank,
                },
            )
            docs.append(doc)
        return docs

    def _rerank(self, query: str, docs: List) -> List:
        """
        简单的重排序：基于相关性分数重排
        
        可扩展为使用 Cross-Encoder 等高级重排序模型
        """
        # 目前使用原始分数排序（分数越低越相关）
        scored = []
        for doc in docs:
            score = doc.metadata.get("score", 0)
            # 如果只有原始距离分数，直接使用
            scored.append((score, doc))

        # 按分数升序排列（分数低 = 更相似）
        scored.sort(key=lambda x: x[0])
        return [doc for _, doc in scored]

    def generate_answer(self, query: str, context: str = "") -> str:
        """直接生成答案（无检索文档时使用）"""
        if not context:
            context = "（无相关参考文档）"
        final_prompt = self.prompt.format(
            context=context, question=query
        )
        response = self.llm.invoke(final_prompt)
        return (
            response.content
            if hasattr(response, 'content')
            else str(response)
        )


# 全局单例
llm_service = LLMService()
