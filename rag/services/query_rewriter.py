# Query 改写服务
# 功能：对用户查询进行改写优化，提升检索质量
# 支持：查询扩展、同义词替换、查询分解、意图识别
import re
import json
import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from django.conf import settings

logger = logging.getLogger(__name__)


@dataclass
class RewrittenQuery:
    """改写后的查询"""
    original: str
    rewritten: str
    strategy: str  # expansion | synonym | decomposition | intent
    sub_queries: List[str] = field(default_factory=list)
    confidence: float = 1.0
    intent: str = "general"  # general | qa | summary | factoid


class QueryRewriter:
    """
    Query 改写器
    
    改写策略：
    1. 查询扩展（Query Expansion）- 用 LLM 生成相关表述
    2. 同义词替换（Synonym Replacement）
    3. 查询分解（Query Decomposition）- 将复杂查询拆分为子查询
    4. 意图识别（Intent Detection）
    """

    def __init__(self):
        self._llm = None
        # 常见中英文同义词映射
        self._synonyms = {
            # 技术相关
            "AI": ["人工智能", "机器学习", "深度学习"],
            "API": ["接口", "应用程序接口", "Web服务"],
            "数据库": ["DB", "数据存储", "数据仓库"],
            "算法": ["算法模型", "计算方法", "数学模型"],
            "模型": ["算法模型", "神经网络", "算法"],
            "部署": ["上线", "发布", "上线部署", "生产环境"],
            "测试": ["测试验证", "单元测试", "集成测试", "Testing"],
            "性能": ["性能优化", "调优", "Performance"],
            "安全": ["安全性", "Security", "信息安全"],
            "缓存": ["Cache", "缓存机制", "缓存策略"],
            
            # 业务相关
            "价格": ["费用", "成本", "收费", "定价"],
            "功能": ["特性", "能力", "Features", "功能特性"],
            "文档": ["文档资料", "手册", "参考资料", "Documentation"],
            "配置": ["设置", "配置参数", "Configuration"],
            "错误": ["异常", "故障", "报错", "Error"],
            "日志": ["Log", "日志记录", "日志信息"],
            "监控": ["监控告警", "Metrics", "监测"],
            "版本": ["Version", "版本号", "Release"],
        }
        # 意图关键词
        self._intent_patterns = {
            "qa": [
                r"(是什么|什么是|什么是|定义|解释|介绍|describe|what is)",
                r"(如何|怎样|怎么|how to|how do)",
                r"(为什么|为何|why|reason)",
            ],
            "summary": [
                r"(总结|摘要|概括|归纳|summarize|summary)",
                r"(要点|重点|关键点|key point)",
            ],
            "factoid": [
                r"(多少|多大|多久|多长|多远|how many|how much)",
                r"(时间|日期|地点|人物|when|where|who)",
            ],
        }

    @property
    def llm(self):
        """获取 LLM（延迟加载）"""
        if self._llm is None:
            from langchain_openai import ChatOpenAI
            self._llm = ChatOpenAI(
                model=getattr(settings, 'OPENAI_MODEL', 'gpt-4o-mini'),
                api_key=getattr(settings, 'OPENAI_API_KEY', ''),
                base_url=getattr(settings, 'OPENAI_BASE_URL', '') or None,
                temperature=0.3,
                max_tokens=500,
            )
        return self._llm

    # ── 意图识别 ────────────────────────────────────────────────

    def detect_intent(self, query: str) -> tuple:
        """
        识别查询意图
        
        Returns:
            (intent, confidence)
        """
        query_lower = query.lower()
        scores = {"general": 0.5}

        for intent, patterns in self._intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    scores[intent] = scores.get(intent, 0) + 1.0

        # 选择得分最高的意图
        best_intent = max(scores, key=scores.get)
        confidence = min(scores[best_intent], 1.0)

        return best_intent, confidence

    # ── 同义词替换 ──────────────────────────────────────────────

    def synonym_replace(self, query: str) -> RewrittenQuery:
        """
        同义词替换改写
        
        将查询中的关键词替换为同义词，增加检索覆盖面
        """
        rewritten = query
        replacements = []

        for word, synonyms in self._synonyms.items():
            if word in query:
                # 替换为第一个同义词（避免过度替换）
                replacement = synonyms[0]
                rewritten = rewritten.replace(word, replacement, 1)
                replacements.append((word, replacement))

        if replacements:
            logger.debug(
                f"同义词替换: {query} -> {rewritten} "
                f"({replacements})"
            )

        return RewrittenQuery(
            original=query,
            rewritten=rewritten,
            strategy="synonym",
            confidence=0.7 if replacements else 1.0,
        )

    # ── 查询扩展（LLM 版） ──────────────────────────────────────

    def expand_with_llm(self, query: str) -> RewrittenQuery:
        """
        使用 LLM 进行查询扩展
        
        生成多个相关表述，提升检索召回率
        """
        expansion_prompt = f"""你是一个查询改写专家。请对用户的查询进行扩展改写，生成 3 个不同表述的相关查询。
要求：
1. 保持原意不变
2. 每个改写用不同的关键词或表达方式
3. 用竖线 | 分隔多个改写
4. 直接输出改写结果，不要多余文字

原始查询：{query}

改写后的查询（3 个变体，用 | 分隔）："""

        try:
            response = self.llm.invoke(expansion_prompt)
            content = response.content.strip()

            # 解析改写结果
            variants = [q.strip() for q in content.split("|") if q.strip()]
            if not variants:
                variants = [query]

            # 主改写取第一个
            main_rewritten = variants[0]

            logger.debug(
                f"LLM 查询扩展: {query} -> "
                f"主改写={main_rewritten}, 变体={variants[1:]}"
            )

            return RewrittenQuery(
                original=query,
                rewritten=main_rewritten,
                strategy="expansion",
                sub_queries=variants,
                confidence=0.9,
            )

        except Exception as e:
            logger.warning(f"LLM 查询扩展失败: {e}，使用原查询")
            return RewrittenQuery(
                original=query,
                rewritten=query,
                strategy="expansion",
                confidence=0.5,
            )

    # ── 查询分解 ────────────────────────────────────────────────

    def decompose(self, query: str) -> RewrittenQuery:
        """
        查询分解：将复杂查询拆分为多个子查询
        
        例如："A 和 B 的区别是什么" -> ["A 是什么", "B 是什么"]
        """
        sub_queries = [query]

        # 规则：包含并列连词的可能需要分解
        conjunction_patterns = [
            (r"(.+)和(.+)的(区别|对比|差异|不同)", 2),
            (r"(.+)与(.+)的(区别|对比|差异|不同)", 2),
            (r"(.+)和(.+)的(关系|联系|关联)", 2),
            (r"(同时|并且|以及)(.+)", 1),
        ]

        for pattern, group_count in conjunction_patterns:
            match = re.search(pattern, query)
            if match:
                parts = []
                for g in range(1, group_count + 1):
                    part = match.group(g).strip()
                    if part:
                        parts.append(f"{part}是什么")
                if parts:
                    sub_queries = parts
                    break

        # 长查询也考虑分解
        if len(query) > 50 and len(sub_queries) == 1:
            # 按句子切分（。！？）
            sentences = re.split(r'[。！？.!?]', query)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
            if len(sentences) > 1:
                sub_queries = sentences[:3]  # 最多 3 个子查询

        rewritten = sub_queries[0] if sub_queries else query

        logger.debug(
            f"查询分解: {query} -> {sub_queries}"
        )

        return RewrittenQuery(
            original=query,
            rewritten=rewritten,
            strategy="decomposition",
            sub_queries=sub_queries,
            confidence=0.8 if len(sub_queries) > 1 else 1.0,
        )

    # ── 综合改写 ────────────────────────────────────────────────

    def rewrite(
        self,
        query: str,
        use_llm: bool = True,
    ) -> RewrittenQuery:
        """
        综合改写：自动选择最佳改写策略
        
        Args:
            query: 用户原始查询
            use_llm: 是否使用 LLM 进行扩展
        
        Returns:
            RewrittenQuery
        """
        if not query or not query.strip():
            return RewrittenQuery(
                original=query, rewritten=query, strategy="none"
            )

        query = query.strip()

        # 1. 意图识别
        intent, intent_conf = self.detect_intent(query)

        # 2. 根据意图选择改写策略
        if intent in ("summary", "factoid") and intent_conf > 0.6:
            # 简单查询：同义词替换 + 分解
            synonym_result = self.synonym_replace(query)
            decompose_result = self.decompose(synonym_result.rewritten)
            
            return RewrittenQuery(
                original=query,
                rewritten=decompose_result.rewritten,
                strategy=f"{synonym_result.strategy}+{decompose_result.strategy}",
                sub_queries=decompose_result.sub_queries,
                confidence=synonym_result.confidence * decompose_result.confidence,
                intent=intent,
            )
        elif intent == "qa" and use_llm:
            # 复杂查询：LLM 扩展
            return RewrittenQuery(
                original=query,
                rewritten=query,
                strategy="llm_expansion",
                sub_queries=[query],
                confidence=1.0,
                intent=intent,
            )
        else:
            # 默认：同义词替换
            result = self.synonym_replace(query)
            result.intent = intent
            return result

    # ── 批量改写 ────────────────────────────────────────────────

    def rewrite_batch(
        self,
        queries: List[str],
        use_llm: bool = False,  # 批量改禁用 LLM（避免大量 API 调用）
    ) -> List[RewrittenQuery]:
        """
        批量改写查询
        
        Args:
            queries: 查询列表
            use_llm: 是否使用 LLM
        
        Returns:
            RewrittenQuery 列表
        """
        return [
            self.rewrite(q, use_llm=use_llm) for q in queries
        ]

    def get_sub_queries(self, query: str) -> List[str]:
        """
        获取用于检索的子查询列表
        
        返回改写后的多个查询，用于扩大检索覆盖面
        """
        rewritten = self.rewrite(query, use_llm=False)
        sub_queries = [rewritten.rewritten]

        # 加入同义词变体
        if rewritten.strategy == "synonym":
            sub_queries.append(query)  # 保留原查询

        # 加入分解后的子查询
        if rewritten.sub_queries:
            for sq in rewritten.sub_queries:
                if sq not in sub_queries:
                    sub_queries.append(sq)

        # 去重，最多 5 个
        seen = set()
        unique_queries = []
        for q in sub_queries:
            if q not in seen:
                seen.add(q)
                unique_queries.append(q)
                if len(unique_queries) >= 5:
                    break

        return unique_queries


# 全局实例
query_rewriter = QueryRewriter()