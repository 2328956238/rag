# 问答API
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from app.services.vector_service import vector_service
from app.services.llm_service import llm_service
import json
import uuid
from datetime import datetime

router = APIRouter()

# 简单的会话存储（生产环境用Redis+数据库）
chat_history_store = {}
chat_sessions = {}


class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    k: int = 3  # 检索几个相关文档


class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]
    session_id: str


class Message(BaseModel):
    role: str
    content: str


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """问答接口"""
    try:
        # 1. 创建或使用session_id
        session_id = request.session_id or str(uuid.uuid4())
        
        # 2. 检索相关文档（RAG核心）
        retrieved_docs = vector_service.similarity_search(
            query=request.question,
            k=request.k
        )
        
        if not retrieved_docs:
            # 没找到相关文档
            return ChatResponse(
                answer="抱歉，知识库中没有找到相关信息。请先上传相关文档。",
                sources=[],
                session_id=session_id
            )
        
        # 3. 调用LLM生成答案
        result = llm_service.answer_with_rag(
            query=request.question,
            retrieved_docs=retrieved_docs
        )
        
        # 4. 存入会话历史
        if session_id not in chat_history_store:
            chat_history_store[session_id] = []
        
        chat_history_store[session_id].append({
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"],
            "timestamp": datetime.now().isoformat()
        })
        
        return ChatResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=session_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答服务错误: {str(e)}")


@router.get("/history/{session_id}")
async def get_history(session_id: str):
    """获取会话历史"""
    if session_id not in chat_history_store:
        return {"messages": [], "session_id": session_id}
    
    return {
        "messages": chat_history_store[session_id],
        "session_id": session_id
    }


@router.get("/sessions")
async def list_sessions():
    """列出所有会话"""
    return {
        "sessions": [
            {
                "session_id": sid,
                "messages_count": len(msgs),
                "last_message": msgs[-1]["question"] if msgs else None
            }
            for sid, msgs in chat_history_store.items()
        ]
    }