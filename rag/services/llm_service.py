# LLM 服务
# 功能：基于检索增强生成答案（RAG）
# 依赖：langchain_openai
# 需要配置：OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL

from django.conf import settings


class LLMService:
    """
    LLM 问答服务 - 使用 RAG（检索增强生成）模式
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
            # 支持自定义 base_url（如 DeepSeek）
            openai_base_url = getattr(settings, 'OPENAI_BASE_URL', '')
            if openai_base_url:
                llm_kwargs["base_url"] = openai_base_url

            self._llm = ChatOpenAI(**llm_kwargs)
        return self._llm

    @property
    def prompt(self):
        """获取提示词模板（延迟加载）"""
        if self._prompt is None:
            # 使用 langchain_core.prompts（LangChain >=1.0）
            from langchain_core.prompts import PromptTemplate

            prompt_template = """你是一个专业的知识库助手。请根据以下参考文档回答用户的问题。

参考文档：
{context}

用户问题：{question}

请根据参考文档回答。如果文档中没有相关信息，请说"根据当前知识库，没有找到相关信息"。回答要简洁明了。

回答"""

            self._prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
        return self._prompt

    def answer_with_rag(self, query: str, retrieved_docs) -> dict:
        """基于 RAG 模式回答问题"""
        context = "\n\n".join([
            f"文档{i+1}:\n{doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
        ])

        final_prompt = self.prompt.format(context=context, question=query)
        response = self.llm.invoke(final_prompt)

        sources = []
        for doc in retrieved_docs:
            content_preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            source_info = {
                "content": content_preview,
                "doc_id": doc.metadata.get("doc_id", "unknown")
            }
            if source_info not in sources:
                sources.append(source_info)

        return {
            "answer": response.content,
            "sources": sources
        }

    def generate_answer(self, query: str, context: str = "") -> str:
        """直接生成答案（无检索文档时使用）"""
        if not context:
            context = "（无相关参考文档）"
        final_prompt = self.prompt.format(context=context, question=query)
        response = self.llm.invoke(final_prompt)
        return response.content if hasattr(response, 'content') else str(response)


# 全局单例
llm_service = LLMService()
