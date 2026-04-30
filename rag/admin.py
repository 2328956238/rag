from django.contrib import admin
from django.contrib.auth.models import User, Group
from django.contrib.auth.admin import UserAdmin, GroupAdmin
from django.utils.html import format_html
from django.urls import reverse
from .models import Document, DocumentChunk, ChatHistory


# ===== 全局 Admin 站点配置 =====
admin.site.site_header = 'RAG 智能知识库管理系统'
admin.site.site_title = 'RAG 知识库'
admin.site.index_title = '📚 欢迎使用 RAG 智能知识库'
admin.site.enable_nav_sidebar = True


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ('filename', 'user', 'status_badge', 'file_size_display', 'uploaded_at', 'chunk_count')
    list_filter = ('status', 'uploaded_at')
    search_fields = ('filename', 'user__username')
    readonly_fields = ('id', 'uploaded_at', 'processed_at')
    list_per_page = 20
    date_hierarchy = 'uploaded_at'
    ordering = ('-uploaded_at',)
    fieldsets = (
        ('基本信息', {
            'fields': ('id', 'user', 'filename', 'file_size_display', 'mime_type')
        }),
        ('处理状态', {
            'fields': ('status', 'chunk_count', 'uploaded_at', 'processed_at')
        }),
    )
    actions = ['reprocess_documents']

    def file_size_display(self, obj):
        """文件大小友好显示"""
        if obj.file_size is None:
            return '-'
        size = obj.file_size
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f'{size:.1f} {unit}'
            size /= 1024
        return f'{size:.1f} TB'
    file_size_display.short_description = '文件大小'
    file_size_display.admin_order_field = 'file_size'

    def status_badge(self, obj):
        """状态徽章"""
        colors = {
            'pending': '#f59e0b',
            'processing': '#3b82f6',
            'completed': '#10b981',
            'failed': '#ef4444',
        }
        color = colors.get(obj.status, '#6b7280')
        return format_html(
            '<span style="display:inline-block;padding:2px 10px;border-radius:12px;'
            'background-color:{};color:white;font-size:12px;font-weight:600;">{}</span>',
            color, obj.get_status_display()
        )
    status_badge.short_description = '状态'
    status_badge.admin_order_field = 'status'

    def reprocess_documents(self, request, queryset):
        """批量重新处理文档"""
        from .tasks import process_document_task
        count = 0
        for doc in queryset.filter(status__in=['pending', 'failed']):
            process_document_task.delay(doc.id)
            count += 1
        self.message_user(request, f'已提交 {count} 个文档重新处理')
    reprocess_documents.short_description = '重新处理所选文档'


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = ('document_link', 'chunk_index', 'chunk_preview', 'created_at')
    list_filter = ('document__filename', 'created_at')
    search_fields = ('document__filename', 'chunk_text')
    readonly_fields = ('id', 'document', 'chunk_index', 'chunk_text', 'vector_id', 'created_at')
    list_per_page = 20
    ordering = ('document', 'chunk_index')

    def document_link(self, obj):
        link = reverse('admin:rag_document_change', args=[obj.document.id])
        return format_html('<a href="{}">{}</a>', link, obj.document.filename)
    document_link.short_description = '所属文档'
    document_link.admin_order_field = 'document__filename'

    def chunk_preview(self, obj):
        return obj.chunk_text[:80] + '...' if len(obj.chunk_text) > 80 else obj.chunk_text
    chunk_preview.short_description = '内容预览'


@admin.register(ChatHistory)
class ChatHistoryAdmin(admin.ModelAdmin):
    list_display = ('user', 'query_preview', 'response_preview', 'documents_count', 'created_at')
    list_filter = ('created_at', 'user', 'documents_used')
    search_fields = ('query', 'response', 'user__username')
    readonly_fields = ('id', 'user', 'query', 'response', 'documents_used', 'created_at')
    list_per_page = 20
    ordering = ('-created_at',)

    def query_preview(self, obj):
        return obj.query[:60] + '...' if len(obj.query) > 60 else obj.query
    query_preview.short_description = '查询'

    def response_preview(self, obj):
        return obj.response[:100] + '...' if len(obj.response) > 100 else obj.response
    response_preview.short_description = '回答'

    def documents_count(self, obj):
        count = obj.documents_used.count()
        return format_html('<span style="font-weight:bold;color:#3b82f6;">{}</span>', count)
    documents_count.short_description = '引用文档数'
