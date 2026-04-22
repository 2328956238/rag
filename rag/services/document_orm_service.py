"""
Django ORM文档服务，替换内存字典
"""
import os
import uuid
from django.utils import timezone
from rag.models import Document, DocumentChunk
from django.contrib.auth.models import User
from django.core.exceptions import ObjectDoesNotExist


class DocumentORMService:
    """使用Django ORM管理文档"""
    
    @staticmethod
    def create_document(
        filename: str,
        file_path: str,
        file_size: int = 0,
        mime_type: str = '',
        user_id=None,
        status='uploading'
    ) -> Document:
        """创建文档记录"""
        user = User.objects.get(pk=user_id) if user_id else None
        doc = Document.objects.create(
            filename=filename,
            file_path=file_path,
            file_size=file_size,
            mime_type=mime_type,
            user=user,
            status=status
        )
        return doc
    
    @staticmethod
    def update_document_status(doc_id: str, status: str, chunk_count: int = 0):
        """更新文档状态"""
        try:
            doc = Document.objects.get(pk=doc_id)
            doc.status = status
            if chunk_count > 0:
                doc.chunk_count = chunk_count
            if status == 'ready':
                doc.processed_at = timezone.now()
            doc.save()
            return doc
        except Document.DoesNotExist:
            raise ValueError(f"文档不存在: {doc_id}")
    
    @staticmethod
    def get_document(doc_id: str) -> Document:
        """获取文档"""
        try:
            return Document.objects.get(pk=doc_id)
        except Document.DoesNotExist:
            raise ValueError(f"文档不存在: {doc_id}")
    
    @staticmethod
    def list_documents(user_id=None, limit=100, offset=0):
        """列出文档"""
        queryset = Document.objects.all()
        if user_id:
            queryset = queryset.filter(user_id=user_id)
        
        total = queryset.count()
        documents = queryset.order_by('-uploaded_at')[offset:offset+limit]
        
        return {
            'documents': [
                {
                    'doc_id': str(doc.id),
                    'filename': doc.filename,
                    'file_size': doc.file_size,
                    'chunk_count': doc.chunk_count,
                    'status': doc.status,
                    'uploaded_at': doc.uploaded_at.isoformat() if doc.uploaded_at else None,
                    'processed_at': doc.processed_at.isoformat() if doc.processed_at else None,
                }
                for doc in documents
            ],
            'total': total,
            'limit': limit,
            'offset': offset
        }
    
    @staticmethod
    def delete_document(doc_id: str):
        """删除文档记录"""
        try:
            doc = Document.objects.get(pk=doc_id)
            # 删除关联的块记录
            DocumentChunk.objects.filter(document=doc).delete()
            # 删除文档记录
            doc.delete()
            return True
        except Document.DoesNotExist:
            return False
    
    @staticmethod
    def add_chunks(doc_id: str, chunks_data):
        """添加文档块记录"""
        try:
            doc = Document.objects.get(pk=doc_id)
            chunk_objects = []
            for i, chunk_data in enumerate(chunks_data):
                chunk = DocumentChunk(
                    document=doc,
                    chunk_index=i,
                    chunk_text=chunk_data.get('text', '')[:1000],  # 只存储前1000字符
                    vector_id=chunk_data.get('vector_id', ''),
                    metadata=chunk_data.get('metadata', {})
                )
                chunk_objects.append(chunk)
            
            DocumentChunk.objects.bulk_create(chunk_objects)
            return len(chunk_objects)
        except Document.DoesNotExist:
            raise ValueError(f"文档不存在: {doc_id}")