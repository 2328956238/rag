# LLM服务：调用OpenAI生成答案
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from app.config import settings
from typing import List, Dict, Any


# 自定义Prompt模板（可选，也可直接用默认的）
CUSTOM_QA_PROMPT = """你是公司的智能客服助手。请根据下面的参考文档回答用户的问题。

参考文档:
{context}

用户问题: {question}

请根据参考文档回答。如果参考文档中没有相关信息，请如实说明"抱歉，我暂时没有找到相关信息"。

回答："""


class LLMService:
    """LLM问答服务"""
    
    def __init__(self):
        # 初始化LLM
        llm_kwargs = {
            "model": settings.openai_model,
            "openai_api_key": settings.openai_api_key,
            "temperature": 0,  # 0=更准确，不要随机发挥
            "max_tokens": 1000
        }
        if settings.openai_base_url:
            llm_kwargs["base_url"] = settings.openai_base_url
        self.llm = ChatOpenAI(**llm_kwargs)
        
        # 自定义Prompt（可选）
        self.prompt_template = PromptTemplate(
            template=CUSTOM_QA_PROMPT,
            input_variables=["context", "question"]
        )
    
    def answer_with_rag(self, query: str, retrieved_docs: List[Document]) -> Dict[str, Any]:
        """
        用RAG方式回答问题
        1. 把检索到的文档内容组装成context
        2. 发送给LLM生成答案
        """
        # 1. 组装上下文（把多个文档内容拼一起）
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        
        # 2. 构建完整的prompt
        prompt = self.prompt_template.format(
            context=context,
            question=query
        )
        
        # 3. 调用LLM
        response = self.llm.invoke(prompt)
        answer = response.content if hasattr(response, 'content') else str(response)
        
        # 4. 返回答案和引用的文档来源
        sources = []
        for doc in retrieved_docs:
            sources.append({
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "metadata": doc.metadata
            })
        
        return {
            "answer": answer,
            "sources": sources,
            "context_docs_count": len(retrieved_docs)
        }

    def generate_answer(self, query: str, context: str) -> str:
        """
        基于给定的上下文生成答案（用于直接传递上下文字符串）
        """
        prompt = self.prompt_template.format(
            context=context,
            question=query
        )
        response = self.llm.invoke(prompt)
        return response.content if hasattr(response, 'content') else str(response)


# 全局实例
llm_service = LLMService()