# 文档管理API - 使用Django ORM
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional, List
from app.config import settings
from app.services.document_service import document_service
from app.services.vector_service import vector_service
from rag.services.document_orm_service import DocumentORMService
import os
import uuid
import shutil

router = APIRouter()


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_count: int
    message: str


class DocumentListItem(BaseModel):
    doc_id: str
    filename: str
    file_size: int
    chunk_count: int
    status: str
    uploaded_at: Optional[str]
    processed_at: Optional[str]


class DocumentListResponse(BaseModel):
    documents: List[DocumentListItem]
    total: int
    limit: int
    offset: int


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    上传文档接口
    - 支持 PDF、DOCX、TXT
    - 自动解析文本并分块
    - 存入向量数据库
    - 使用Django ORM持久化
    """
    # 1. 检查文件类型
    allowed_extensions = ['.pdf', '.docx', '.txt']
    file_ext = os.path.splitext(file.filename)[-1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型，仅支持: {allowed_extensions}"
        )
    
    # 2. 生成文档ID
    doc_id = str(uuid.uuid4())
    
    # 3. 保存上传的文件
    file_path = os.path.join(settings.documents_storage, f"{doc_id}{file_ext}")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # 获取文件大小
        file_size = os.path.getsize(file_path)
        
        # 4. 在数据库中创建文档记录
        doc = DocumentORMService.create_document(
            filename=file.filename,
            file_path=file_path,
            file_size=file_size,
            mime_type=file.content_type,
            status='uploading'
        )
        doc_id = str(doc.id)
        
        # 5. 解析文档（加载+分块）
        chunks = document_service.process_document(file_path)
        
        # 6. 存入向量数据库
        vector_service.add_documents(chunks, doc_id=doc_id)
        
        # 7. 更新文档状态
        DocumentORMService.update_document_status(
            doc_id=doc_id,
            status='ready',
            chunk_count=len(chunks)
        )
        
        # 8. 可选：存储块记录
        chunks_data = [
            {
                'text': chunk.page_content[:1000],
                'vector_id': f"{doc_id}_{i}",
                'metadata': chunk.metadata
            }
            for i, chunk in enumerate(chunks)
        ]
        DocumentORMService.add_chunks(doc_id, chunks_data)
        
        return UploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            chunks_count=len(chunks),
            message="文档上传成功，已入库"
        )
        
    except Exception as e:
        # 清理：删除文件
        if os.path.exists(file_path):
            os.remove(file_path)
        # 清理：删除数据库记录（如果已创建）
        try:
            DocumentORMService.delete_document(doc_id)
        except:
            pass
        raise HTTPException(status_code=500, detail=f"文档处理失败: {str(e)}")


@router.get("/list", response_model=DocumentListResponse)
async def list_documents(
    user_id: Optional[str] = None,
    limit: int = 100,
    offset: int = 0
):
    """列出所有已上传的文档（使用Django ORM）"""
    result = DocumentORMService.list_documents(
        user_id=user_id,
        limit=limit,
        offset=offset
    )
    return result


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """删除文档"""
    # 1. 检查文档是否存在
    try:
        doc = DocumentORMService.get_document(doc_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    # 2. 删除向量数据
    vector_service.delete_by_doc_id(doc_id)
    
    # 3. 删除文件
    file_path = doc.file_path
    if os.path.exists(file_path):
        os.remove(file_path)
    
    # 4. 删除数据库记录
    DocumentORMService.delete_document(doc_id)
    
    return {"message": "文档删除成功"}