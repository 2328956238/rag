"""Django REST Framework视图"""
import os
import uuid
import logging

from django.utils import timezone
from django.conf import settings as django_settings
from django.shortcuts import render, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from django.db import models
from django.contrib.auth.models import User

from rest_framework import viewsets, status, permissions
from rest_framework.decorators import action, authentication_classes, permission_classes
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import Document, DocumentChunk, ChatHistory
from .serializers import (
    DocumentSerializer, DocumentChunkSerializer, ChatHistorySerializer,
    UploadDocumentSerializer, QuerySerializer, UserSerializer
)
from .tasks import process_document_async

# 使用 rag.services（基于 Django settings，无 pydantic 依赖）
from rag.services.document_service import document_service
from rag.services.vector_service import vector_service
from rag.services.llm_service import llm_service

logger = logging.getLogger(__name__)


class UserViewSet(viewsets.ModelViewSet):
    """用户管理"""
    queryset = User.objects.all().order_by('-date_joined')
    serializer_class = UserSerializer
    permission_classes = [permissions.IsAdminUser]


class DocumentViewSet(viewsets.ModelViewSet):
    """文档管理"""
    queryset = Document.objects.all().order_by('-uploaded_at')
    serializer_class = DocumentSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]

    def get_queryset(self):
        queryset = super().get_queryset()
        if not self.request.user.is_staff:
            if self.request.user.is_authenticated:
                queryset = queryset.filter(user=self.request.user)
            else:
                queryset = Document.objects.none()
        return queryset

    def perform_create(self, serializer):
        if self.request.user.is_authenticated:
            serializer.save(user=self.request.user)
        else:
            serializer.save()

    @action(detail=True, methods=['post'])
    def reprocess(self, request, pk=None):
        document = self.get_object()
        task = process_document_async.delay(str(document.id), document.file_path)
        return Response({
            'message': '文档已加入处理队列',
            'task_id': task.id,
            'document_id': str(document.id)
        })

    @action(detail=False, methods=['get'])
    def stats(self, request):
        total = Document.objects.count()
        by_status = Document.objects.values('status').annotate(count=models.Count('id'))
        by_user = Document.objects.values('user__username').annotate(count=models.Count('id'))
        return Response({
            'total': total,
            'by_status': list(by_status),
            'by_user': list(by_user),
        })


class DocumentChunkViewSet(viewsets.ReadOnlyModelViewSet):
    """文档分块查看"""
    queryset = DocumentChunk.objects.all().order_by('document', 'chunk_index')
    serializer_class = DocumentChunkSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]

    def get_queryset(self):
        queryset = super().get_queryset()
        document_id = self.request.query_params.get('document_id')
        if document_id:
            queryset = queryset.filter(document_id=document_id)
        return queryset


class ChatHistoryViewSet(viewsets.ModelViewSet):
    """聊天历史管理"""
    queryset = ChatHistory.objects.all().order_by('-created_at')
    serializer_class = ChatHistorySerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]

    def get_queryset(self):
        queryset = super().get_queryset()
        if not self.request.user.is_staff:
            if self.request.user.is_authenticated:
                queryset = queryset.filter(user=self.request.user)
            else:
                queryset = Document.objects.none()
        return queryset

    def perform_create(self, serializer):
        serializer.save(user=self.request.user if self.request.user.is_authenticated else None)


class UploadDocumentView(APIView):
    """上传文档API"""
    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        serializer = UploadDocumentSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        file = serializer.validated_data['file']
        user_id = serializer.validated_data.get('user_id', request.user.id)

        doc_id = uuid.uuid4()
        file_ext = os.path.splitext(file.name)[-1].lower()
        file_path = os.path.join(django_settings.DOCUMENTS_STORAGE, f"{doc_id}{file_ext}")

        with open(file_path, 'wb') as f:
            for chunk in file.chunks():
                f.write(chunk)

        document = Document.objects.create(
            id=doc_id,
            user_id=user_id,
            filename=file.name,
            file_path=file_path,
            file_size=file.size,
            mime_type=file.content_type,
            status='uploading'
        )

        task = process_document_async.delay(str(doc_id), file_path)

        return Response({
            'doc_id': str(doc_id),
            'filename': file.name,
            'task_id': task.id,
            'message': '文档已上传，正在异步处理'
        }, status=status.HTTP_202_ACCEPTED)


@method_decorator(csrf_exempt, name='dispatch')
class QueryView(APIView):
    """查询API - 支持匿名和认证用户（集成增强RAG）"""
    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def _try_get_user(self, request):
        """尝试从 JWT token 获取用户，失败则返回 None"""
        try:
            from rest_framework_simplejwt.authentication import JWTAuthentication
            auth_header = request.META.get('HTTP_AUTHORIZATION', '')
            if auth_header.startswith('Bearer '):
                validated = JWTAuthentication().get_validated_token(
                    auth_header.split(' ')[1]
                )
                return JWTAuthentication().get_user(validated)
        except Exception:
            pass
        return None

    def post(self, request):
        logger.info("QueryView post called with data: %s", request.data)

        serializer = QuerySerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        query = serializer.validated_data['query']
        k = serializer.validated_data.get('k', 3)
        use_enhanced = serializer.validated_data.get('use_enhanced', True)
        use_cache = serializer.validated_data.get('use_cache', True)
        use_rewrite = serializer.validated_data.get('use_rewrite', True)
        use_mmr = serializer.validated_data.get('use_mmr', False)

        try:
            if use_enhanced:
                # 使用增强版 RAG（含追踪、改写、缓存）
                def search_fn(q, k=k):
                    return vector_service.similarity_search(q, k=k)

                result = llm_service.enhanced_rag(
                    query=query,
                    search_fn=search_fn,
                    k=k,
                    use_cache=use_cache,
                    use_rewrite=use_rewrite,
                    use_mmr=use_mmr,
                )
                answer = result['answer']
                sources = result.get('sources', [])
            else:
                # 使用标准 RAG
                retrieved_docs = vector_service.similarity_search(query, k=k)
                if retrieved_docs:
                    result = llm_service.answer_with_rag(query, retrieved_docs)
                    answer = result['answer']
                    sources = result.get('sources', [])
                else:
                    answer = llm_service.generate_answer(query, context="")
                    sources = []

            # 保存聊天历史
            try:
                user = self._try_get_user(request)
                chat = ChatHistory.objects.create(
                    user=user,
                    query=query,
                    response=answer
                )
            except Exception as e:
                logger.warning(f"保存聊天历史失败: {e}")

            return Response({
                'answer': answer,
                'sources': sources,
                'query': query,
                'docs_count': len(sources),
            })

        except Exception as e:
            logger.error(f"查询处理失败: {e}", exc_info=True)
            return Response({
                'error': str(e),
                'answer': f'抱歉，查询处理时出错: {str(e)}',
                'query': query
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ── 新增：可观测性 API 端点 ─────────────────────────────────────

class TracingView(APIView):
    """全链路追踪查看API（方向⑥）"""
    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        """获取最近的追踪数据"""
        from rag.services.tracing import rag_tracer, format_trace_report

        limit = int(request.query_params.get('limit', 20))
        slow = request.query_params.get('slow')
        threshold = float(request.query_params.get('threshold', 3000))

        if slow:
            traces = rag_tracer.get_slow_traces(
                threshold_ms=threshold, limit=limit
            )
        else:
            traces = rag_tracer.get_recent_traces(limit=limit)

        summary = rag_tracer.get_summary()

        return Response({
            'summary': summary,
            'traces': traces,
            'trace_count': len(traces),
        })

    def delete(self, request):
        """清空追踪数据"""
        from rag.services.tracing import rag_tracer
        rag_tracer._traces.clear()
        return Response({'message': '追踪数据已清空'})


class EmbeddingServiceView(APIView):
    """Embedding 微服务API（方向⑤）"""
    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        """获取 Embedding 服务状态"""
        from rag.services.embedding_service import embedding_service
        return Response({
            'stats': embedding_service.get_stats(),
            'health': embedding_service.health_check(),
        })

    def post(self, request):
        """调用 Embedding 服务"""
        from rag.services.embedding_service import embedding_service

        text = request.data.get('text', '')
        texts = request.data.get('texts', [])

        if not text and not texts:
            return Response(
                {'error': '请提供 text 或 texts 参数'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if text:
            result = embedding_service.embed_query(text)
            return Response({
                'vector': result.vector.tolist(),
                'dimension': result.dimension,
                'latency_ms': result.latency_ms,
                'cache_hit': result.cache_hit,
                'model': result.model,
            })

        if texts:
            result = embedding_service.embed_documents(texts)
            return Response({
                'vectors': [r.vector.tolist() for r in result.results],
                'dimension': result.results[0].dimension if result.results else 0,
                'total_latency_ms': result.total_latency_ms,
                'avg_latency_ms': result.avg_latency_ms,
                'cache_hits': result.cache_hits,
            })


class CacheServiceView(APIView):
    """缓存服务API（方向⑤）"""
    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        """获取缓存统计"""
        from rag.services.cache_service import rag_cache
        return Response(rag_cache.get_stats())

    def delete(self, request):
        """清空缓存"""
        from rag.services.cache_service import rag_cache
        cache_type = request.data.get('cache_type', None)
        rag_cache.clear(cache_type=cache_type)
        return Response({'message': f'缓存已清空: {cache_type or "all"}'})


class EvaluationView(APIView):
    """检索评估API（方向④）"""
    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        """获取评估结果摘要或运行对比实验"""
        from rag.services.evaluation import (
            evaluator, run_comparison_experiment, create_test_set_from_db
        )

        action = request.query_params.get('action', 'status')

        if action == 'status':
            return Response({
                'test_queries_count': len(evaluator.test_queries),
                'has_test_data': len(evaluator.test_queries) > 0,
            })

        elif action == 'build_test_set':
            max_queries = int(request.query_params.get('max_queries', 30))
            count = create_test_set_from_db(max_queries=max_queries)
            return Response({
                'message': f'已生成 {count} 条测试查询',
                'count': count,
            })

        elif action == 'run_comparison':
            report = run_comparison_experiment(k=5)
            return Response(report.to_dict())

        else:
            return Response({
                'error': f'未知操作: {action}',
                'available_actions': ['status', 'build_test_set', 'run_comparison'],
            })


class QueryRewriteView(APIView):
    """Query 改写API（方向⑤）"""
    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def post(self, request):
        """改写查询"""
        from rag.services.query_rewriter import query_rewriter

        query = request.data.get('query', '')
        if not query:
            return Response(
                {'error': '请提供 query 参数'},
                status=status.HTTP_400_BAD_REQUEST
            )

        use_llm = request.data.get('use_llm', False)
        result = query_rewriter.rewrite(query, use_llm=use_llm)
        sub_queries = query_rewriter.get_sub_queries(query)

        return Response({
            'original': result.original,
            'rewritten': result.rewritten,
            'strategy': result.strategy,
            'intent': result.intent,
            'sub_queries': sub_queries,
            'confidence': result.confidence,
        })


class FaissIndexView(APIView):
    """FAISS 索引管理API（方向④）"""
    authentication_classes = []
    permission_classes = [permissions.AllowAny]

    def get(self, request):
        """获取索引统计"""
        stats = vector_service.get_faiss_stats()
        return Response(stats)

    def post(self, request):
        """索引操作"""
        action = request.data.get('action', 'stats')

        if action == 'rebuild':
            result = vector_service.rebuild_faiss_index()
            return Response(result)

        return Response(
            {'error': f'未知操作: {action}'},
            status=status.HTTP_400_BAD_REQUEST
        )


# ── 原有视图 ────────────────────────────────────────────────────

def index_view(request):
    """首页视图"""
    return render(request, 'rag/index.html')


CHAT_PAGE = """
<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAG 知识库问答</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f0f2f5; height: 100vh; display: flex; flex-direction: column; }
  header { background: #4a6fa5; color: white; padding: 16px 24px; font-size: 18px;
           font-weight: 600; display: flex; align-items: center; gap: 12px; }
  header .logo { width: 32px; height: 32px; background: white; border-radius: 8px;
                 display: flex; align-items: center; justify-content: center;
                 color: #4a6fa5; font-weight: 900; font-size: 18px; }
  .chat-container { flex: 1; overflow-y: auto; padding: 24px; max-width: 800px;
                    margin: 0 auto; width: 100%; }
  .message { margin-bottom: 16px; animation: fadeIn 0.3s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); }
                      to { opacity: 1; transform: translateY(0); } }
  .message.user .bubble { background: #4a6fa5; color: white; margin-left: 60px;
                          border-radius: 18px 18px 4px 18px; }
  .message.ai .bubble  { background: white; color: #333; margin-right: 60px;
                          border-radius: 18px 18px 18px 4px;
                          box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
  .message.system .bubble { background: #fff3cd; color: #856404; margin: 0 auto;
                            border-radius: 12px; text-align: center; font-size: 14px; }
  .bubble { padding: 12px 16px; line-height: 1.6; font-size: 15px; }
  .bubble .sources { margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(0,0,0,0.1);
                      font-size: 13px; color: #666; }
  .bubble .sources li { margin: 4px 0; padding-left: 12px; position: relative; }
  .bubble .sources li::before { content: "📄"; position: absolute; left: 0; font-size: 11px; }
  .bubble .docs-badge { display: inline-block; background: #e8f0fe; color: #4a6fa5;
                         padding: 2px 8px; border-radius: 12px; font-size: 12px; margin-bottom: 6px; }
  .input-area { background: white; padding: 16px 24px; border-top: 1px solid #e0e0e0;
                max-width: 800px; margin: 0 auto; width: 100%; }
  .input-row { display: flex; gap: 12px; }
  .input-row input { flex: 1; padding: 12px 16px; border: 2px solid #e0e0e0;
                     border-radius: 24px; font-size: 15px; outline: none;
                     transition: border-color 0.2s; }
  .input-row input:focus { border-color: #4a6fa5; }
  .input-row button { padding: 12px 24px; background: #4a6fa5; color: white;
                      border: none; border-radius: 24px; font-size: 15px;
                      cursor: pointer; font-weight: 500; transition: background 0.2s; }
  .input-row button:hover { background: #3a5a8a; }
  .input-row button:disabled { background: #ccc; cursor: not-allowed; }
  .input-row button .send-icon { margin-left: 4px; }
  .typing { display: flex; align-items: center; gap: 8px; color: #888; font-size: 14px;
             padding: 8px 4px; }
  .typing-dots span { width: 6px; height: 6px; background: #888; border-radius: 50%;
                       display: inline-block; animation: bounce 1.4s infinite; }
  .typing-dots span:nth-child(2) { animation-delay: 0.2s; }
  .typing-dots span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce { 0%, 80%, 100% { transform: translateY(0); }
                     40% { transform: translateY(-6px); } }
  .empty-state { text-align: center; padding: 60px 20px; color: #888; }
  .empty-state .icon { font-size: 48px; margin-bottom: 16px; }
  .empty-state p { font-size: 15px; }
</style>
</head>
<body>
<header>
  <div class="logo">R</div>
  RAG 知识库问答
</header>

<div class="chat-container" id="chat">
  <div class="empty-state" id="empty">
    <div class="icon">💬</div>
    <p>输入问题，开始知识库问答</p>
  </div>
</div>

<div class="input-area">
  <div class="input-row">
    <input type="text" id="queryInput" placeholder="输入你的问题..."
           onkeydown="if(event.key==='Enter') sendQuery()">
    <button id="sendBtn" onclick="sendQuery()">
      发送 <span class="send-icon">➤</span>
    </button>
  </div>
</div>

<script>
let loading = false;

function addMessage(role, html) {
  const chat = document.getElementById('chat');
  document.getElementById('empty').style.display = 'none';
  const div = document.createElement('div');
  div.className = 'message ' + role;
  div.innerHTML = '<div class="bubble">' + html + '</div>';
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function setLoading(on) {
  loading = on;
  const btn = document.getElementById('sendBtn');
  const input = document.getElementById('queryInput');
  btn.disabled = on;
  input.disabled = on;
  if (on) {
    const typing = document.createElement('div');
    typing.className = 'message ai typing';
    typing.id = 'typing';
    typing.innerHTML = '<div class="bubble"><div class="typing-dots"><span></span><span></span><span></span></div> 正在思考...</div>';
    chat.appendChild(typing);
    chat.scrollTop = chat.scrollHeight;
  } else {
    const t = document.getElementById('typing');
    if (t) t.remove();
  }
  btn.innerHTML = on ? '思考中...' : '发送 <span class="send-icon">➤</span>';
}

async function sendQuery() {
  if (loading) return;
  const input = document.getElementById('queryInput');
  const query = input.value.trim();
  if (!query) return;

  input.value = '';
  addMessage('user', escapeHtml(query));
  setLoading(true);

  try {
    const resp = await fetch('/api/query/', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query, k: 3})
    });
    const data = await resp.json();

    if (data.error) {
      addMessage('system', '⚠️ 出错了：' + escapeHtml(data.error));
    } else {
      let html = escapeHtml(data.answer || '（无回答）');
      if (data.docs_count > 0) {
        html += '<div class="docs-badge">📚 参考了 ' + data.docs_count + ' 个文档片段</div>';
      }
      if (data.sources && data.sources.length > 0) {
        html += '<ul class="sources">';
        for (const s of data.sources.slice(0, 3)) {
          const snippet = s.content ? s.content.substring(0, 150) + '...' : '';
          if (snippet) html += '<li>' + escapeHtml(snippet) + '</li>';
        }
        html += '</ul>';
      }
      addMessage('ai', html);
    }
  } catch(e) {
    addMessage('system', '⚠️ 网络错误：' + e.message);
  }

  setLoading(false);
  document.getElementById('queryInput').disabled = false;
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}
</script>
</body>
</html>
"""


def chat_page(request):
    """带样式的查询页面"""
    from django.http import HttpResponse
    return HttpResponse(CHAT_PAGE, content_type='text/html; charset=utf-8')


def health_check(request):
    """健康检查端点"""
    from django.db import connection
    import time

    checks = {}

    # 数据库检查
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        checks['database'] = {'status': 'ok', 'latency_ms': 0}
    except Exception as e:
        checks['database'] = {'status': 'error', 'error': str(e)}

    # Redis检查
    try:
        import redis
        start = time.time()
        redis_client = redis.from_url(django_settings.CELERY_BROKER_URL)
        redis_client.ping()
        latency = (time.time() - start) * 1000
        checks['redis'] = {'status': 'ok', 'latency_ms': round(latency, 2)}
    except Exception as e:
        checks['redis'] = {'status': 'error', 'error': str(e)}

    # 向量数据库检查
    try:
        doc_count = DocumentChunk.objects.count()
        checks['vector_db'] = {'status': 'ok', 'document_chunks': doc_count}
    except Exception as e:
        checks['vector_db'] = {'status': 'error', 'error': str(e)}

    # Embedding 服务检查
    try:
        from rag.services.embedding_service import embedding_service
        health = embedding_service.health_check()
        checks['embedding_service'] = health
    except Exception as e:
        checks['embedding_service'] = {'status': 'error', 'error': str(e)}

    all_ok = all(
        check.get('status') == 'ok' or check.get('status') == 'healthy'
        for check in checks.values()
    )
    status_code = 200 if all_ok else 503

    return JsonResponse({
        'status': 'healthy' if all_ok else 'unhealthy',
        'timestamp': timezone.now().isoformat(),
        'checks': checks
    }, status=status_code)
