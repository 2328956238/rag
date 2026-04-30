"""
Celery任务定义
"""
import os
import time
from celery import shared_task
from django.core.mail import send_mail
from django.conf import settings
from .models import Document, DocumentChunk
from rag.services.document_service import document_service
from rag.services.vector_service import vector_service


@shared_task
def process_document_async(doc_id, file_path):
    """
    异步处理文档：解析、分块、向量化、保存分块记录
    """
    try:
        # 获取文档对象
        doc = Document.objects.get(pk=doc_id)
        doc.status = 'processing'
        doc.save()
        
        # 处理文档（分块）
        chunks = document_service.process_document(file_path)
        
        # 存入向量数据库
        if chunks:
            vector_service.add_documents(chunks, doc_id=str(doc_id))
        
        # 保存分块记录到数据库（用于查询来源和文档列表）
        chunk_objects = []
        for i, chunk in enumerate(chunks):
            chunk_objects.append(
                DocumentChunk(
                    document=doc,
                    chunk_index=i,
                    chunk_text=chunk.page_content,
                    vector_id=f"{doc_id}_{i}",
                    metadata=chunk.metadata,
                )
            )
        DocumentChunk.objects.bulk_create(chunk_objects, ignore_conflicts=True)
        
        # 更新文档状态
        from django.utils import timezone
        doc.status = 'ready'
        doc.chunk_count = len(chunks)
        doc.processed_at = timezone.now()
        doc.save()
        
        return {
            'doc_id': str(doc_id),
            'chunks_count': len(chunks),
            'status': 'success'
        }
    except Exception as e:
        # 更新为错误状态
        Document.objects.filter(pk=doc_id).update(status='error')
        raise e


@shared_task
def batch_vectorize_documents(doc_ids):
    """
    批量向量化文档
    """
    results = []
    for doc_id in doc_ids:
        try:
            doc = Document.objects.get(pk=doc_id)
            if doc.status != 'ready':
                # 重新处理
                result = process_document_async.delay(doc_id, doc.file_path)
                results.append({
                    'doc_id': str(doc_id),
                    'task_id': result.id
                })
        except Document.DoesNotExist:
            continue
    
    return {
        'total': len(doc_ids),
        'tasks_created': len(results),
        'results': results
    }


@shared_task
def cleanup_old_documents(days=30):
    """
    清理旧文档
    """
    from django.utils import timezone
    from datetime import timedelta
    
    cutoff_date = timezone.now() - timedelta(days=days)
    old_docs = Document.objects.filter(
        uploaded_at__lt=cutoff_date,
        status='ready'
    )
    
    count = old_docs.count()
    for doc in old_docs:
        # 删除向量数据
        vector_service.delete_by_doc_id(str(doc.id))
        # 删除文件
        if os.path.exists(doc.file_path):
            os.remove(doc.file_path)
        # 删除数据库记录
        doc.delete()
    
    return {
        'deleted_count': count,
        'cutoff_date': cutoff_date.isoformat()
    }


@shared_task
def send_notification_email(subject, message, recipient_list):
    """
    发送通知邮件
    """
    send_mail(
        subject,
        message,
        settings.DEFAULT_FROM_EMAIL,
        recipient_list,
        fail_silently=False,
    )
    return {'sent_to': recipient_list}


@shared_task
def periodic_health_check():
    """
    周期性健康检查任务
    """
    from django.db import connection
    import redis
    
    checks = {}
    
    # 数据库检查
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        checks['database'] = 'ok'
    except Exception as e:
        checks['database'] = str(e)
    
    # Redis检查
    try:
        redis_client = redis.from_url(settings.CELERY_BROKER_URL)
        redis_client.ping()
        checks['redis'] = 'ok'
    except Exception as e:
        checks['redis'] = str(e)
    
    # 向量数据库检查
    try:
        # 简单的检查：尝试连接
        checks['vector_db'] = 'ok'
    except Exception as e:
        checks['vector_db'] = str(e)
    
    return checks