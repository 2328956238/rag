# Django REST Framework URL路由配置
from django.urls import path, include
from rest_framework.routers import DefaultRouter
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView
from drf_spectacular.views import SpectacularAPIView, SpectacularRedocView, SpectacularSwaggerView
from . import views

# 创建路由器并注册视图集
router = DefaultRouter()
router.register(r'users', views.UserViewSet, basename='user')
router.register(r'documents', views.DocumentViewSet, basename='document')
router.register(r'chunks', views.DocumentChunkViewSet, basename='chunk')
router.register(r'chats', views.ChatHistoryViewSet, basename='chat')

app_name = 'rag'

urlpatterns = [
    # 首页
    path('', views.index_view, name='index'),
    
    # API文档
    path('schema/', SpectacularAPIView.as_view(), name='schema'),
    path('swagger/', SpectacularSwaggerView.as_view(url_name='rag:schema'), name='swagger-ui'),
    path('redoc/', SpectacularRedocView.as_view(url_name='rag:schema'), name='redoc'),
    
    # JWT认证
    path('token/', TokenObtainPairView.as_view(), name='token_obtain_pair'),
    path('token/refresh/', TokenRefreshView.as_view(), name='token_refresh'),
    
    # 包含路由器路由
    path('', include(router.urls)),
    
    # 自定义端点
    path('upload/', views.UploadDocumentView.as_view(), name='upload'),
    path('documents/upload/', views.UploadDocumentView.as_view(), name='upload-documents'),
    path('query/', views.QueryView.as_view(), name='query'),
    path('chat/', views.chat_page, name='chat'),
    
    # 健康检查
    path('health/', views.health_check, name='health'),
    
    # ===== 新增 API（方向④⑤⑥） =====
    # 全链路追踪（方向⑥）
    path('tracing/', views.TracingView.as_view(), name='tracing'),
    # Embedding 微服务（方向⑤）
    path('embedding/', views.EmbeddingServiceView.as_view(), name='embedding'),
    # 缓存服务（方向⑤）
    path('cache/', views.CacheServiceView.as_view(), name='cache'),
    # 检索评估 / 对比实验（方向④）
    path('evaluate/', views.EvaluationView.as_view(), name='evaluate'),
    # Query 改写（方向⑤）
    path('rewrite/', views.QueryRewriteView.as_view(), name='rewrite'),
    # FAISS 索引管理（方向④）
    path('faiss/', views.FaissIndexView.as_view(), name='faiss'),
]

# 为向后兼容性添加旧版FastAPI路由（可选）
# 注意：旧版FastAPI路由在app/main.py中定义，与这些Django路由共存